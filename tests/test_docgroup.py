# SPDX-License-Identifier: AGPL-3.0-only
"""The hook at stage 3 with a screen's document (docgroup.py, Pipeline.group_doc):
one block per cell, the rooms, the rows the model
missed, the geometry over a list given as one text, the two guards on kept cells, a known kind's
rows laid over lines of another count, and stage 5 (what is content) on its own
and in the hook. No OCR, no frame: the static grouping.

    python -m unittest discover -s tests -t tests -p test_docgroup.py   (from the repository's top)
"""
import unittest

from palimpsest import docgroup as G
from palimpsest import regions as R
from palimpsest import screendoc as D

SIZE = (256, 224)


def chars_of(x, y, text, w=8, h=8):
    return [{"char": c, "box": [x + k * w, y, w, h]} for k, c in enumerate(text)]


def line(i, x, y, text="あいう", w=8, h=8):
    """A line read: `text`, one character every `w` pixels from x."""
    return {"index": i, "box": [x, y, w * len(text), h], "chars": chars_of(x, y, text, w, h), "meiki": text,
            "paddle": text, "vision": text}


def doc(*windows, marks=()):
    return D.document(SIZE, list(windows), "taught", marks)


def win(role, rect, rows=None, text=None, **more):
    return D.window("w1" if not more.get("id") else more.pop("id"), role, rect, True, 0.9, "taught", rows=rows,
                    text=text, more=more or None)


def row(y, *cells, x0=10, x1=200, h=10):
    return D.row([x0, y, x1, y + h], [(c[0], c[1]) for c in cells])


class Hook(unittest.TestCase):
    """The hook with its two guards (stage 5 off: what decides a kept place without it)."""
    @classmethod
    def setUpClass(cls):
        from palimpsest import pipeline
        cls.P = pipeline.Pipeline

    def setUp(self):
        G.CONTENT = False
        self.addCleanup(setattr, G, "CONTENT", True)

    def group(self, lines, d, japanese=True):
        return self.P.group(lines, japanese=japanese, regions=d, seen=[])

    def test_one_block_per_cell(self):
        rows = [row(20 + 16 * k, ([16, 20 + 16 * k, 90, 30 + 16 * k], "name"), ([120, 20 + 16 * k, 160, 30 + 16 * k], "value"))
                for k in range(4)]
        d = doc(win("menu_list", [8, 12, 208, 100], rows=rows))
        lines = [line(k, 18, 21 + 16 * k, "やくそう") for k in range(4)] + \
            [line(4 + k, 122, 21 + 16 * k, "１２") for k in range(4)]
        groups = self.group(lines, d)
        self.assertEqual(sorted(g["lines"] for g in groups), [[0], [1], [2], [3]])  # the figures left as drawn
        g = min(groups, key=lambda g: g["y0"])
        self.assertEqual(g["slot"]["kind"], "menu")          # the window's kind
        self.assertEqual(g["slot"]["lines"], 1)              # one line read: one line written
        # Its room: from its ink to the next column's start (the value cell at 120), GAP off.
        self.assertEqual(g["slot"]["rect"], [18, 20, 120 - G.GAP, 30])

    def test_room_to_the_window_inner_edge(self):
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 90, 30], "text"))]))
        [g] = self.group([line(0, 18, 21, "はい")], d)
        # No column to its right: the window's right edge less the left margin its text keeps (18 - 8).
        self.assertEqual(g["slot"]["rect"], [18, 20, 208 - 10, 30])

    def test_rows_the_model_missed_are_rows(self):
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 90, 30], "text"))]))
        lines = [line(0, 18, 21, "はい"), line(1, 18, 37, "いいえ"), line(2, 18, 53, "やめる")]
        groups = self.group(lines, d)
        self.assertEqual(sorted(g["lines"] for g in groups), [[0], [1], [2]])
        _, _, _, stats, _ = G.prepare(d, lines)
        self.assertEqual(stats["missed_rows"], 2)

    def test_a_list_window_without_rows_is_rows(self):
        d = doc(win("menu_list", [8, 12, 208, 100], text=[[16, 20, 120, 70]]))
        lines = [line(k, 18, 21 + 16 * k, "たたかう") for k in range(3)]
        self.assertEqual(sorted(g["lines"] for g in self.group(lines, d)), [[0], [1], [2]])

    def test_the_geometry_wins_over_a_list_in_one_cell(self):
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 200, 80], "text"), h=60)]))
        lines = [line(k, 18, 21 + 12 * k, "どうぐ") for k in range(4)]  # four short lines in one cell
        groups = self.group(lines, d)
        self.assertEqual(sorted(g["lines"] for g in groups), [[0], [1], [2], [3]])

    def test_an_item_on_two_lines_is_one_block(self):
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 200, 44], "text"), h=24)]))
        lines = [line(0, 18, 21, "ひっさつわざのなまえ"), line(1, 18, 33, "せつめいのつづき")]
        [g] = self.group(lines, d)
        self.assertEqual(g["lines"], [0, 1])
        self.assertEqual(g["slot"]["lines"], 2)

    def test_running_text_is_one_block(self):
        d = doc(win("dialogue", [8, 150, 248, 216], text=[[20, 160, 200, 200]]))
        lines = [line(0, 20, 160, "こんにちは"), line(1, 20, 172, "げんきですか"), line(2, 20, 184, "はい")]
        [g] = self.group(lines, d)
        self.assertEqual(g["lines"], [0, 1, 2])
        self.assertEqual(g["slot"]["kind"], "dialogue")

    def test_a_line_across_text_and_keep_is_cut(self):
        # Guard 1: a move's name and its pad inputs read as one line; the inputs are kept.
        cells = (([16, 20, 90, 30], "text"), ([96, 20, 150, 30], "keep"))
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, *cells)]))
        name_and_inputs = line(0, 18, 21, "わざ↓↘→Ｐ")  # 2 kana from 18, then four inputs from 34
        name_and_inputs["chars"] = chars_of(18, 21, "わざ") + chars_of(100, 21, "↓↘→Ｐ")
        name_and_inputs["box"] = [18, 21, 150 - 18, 8]
        lines = [name_and_inputs]
        [g] = self.group(lines, d)
        self.assertEqual(g["lines"], [0])
        self.assertEqual(lines[0]["box"], [18, 21, 16, 8])  # the text part only: the inputs stay as drawn
        self.assertEqual(lines[0]["meiki"], "わざ")
        self.assertEqual(G.prepare(d, [name_and_inputs])[3]["cut"], 1)

    def test_text_on_both_sides_of_a_keep_is_two_pieces(self):
        cells = (([16, 20, 60, 30], "text"), ([60, 20, 80, 30], "keep"), ([80, 20, 200, 30], "text"))
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, *cells)]))
        l = line(0, 18, 21, "あい★うえ")
        l["chars"] = chars_of(18, 21, "あい") + chars_of(64, 21, "★") + chars_of(84, 21, "うえ")
        l["box"] = [18, 21, 84 + 16 - 18, 8]
        lines = [l]
        groups = self.group(lines, d)
        self.assertEqual(sorted(g["lines"] for g in groups), [[0], [1]])
        self.assertEqual(sorted(x["meiki"] for x in lines), ["あい", "うえ"])

    def test_a_keep_over_japanese_is_not_honoured(self):
        # Guard 2: the model marks a Japanese title to keep; it is translated all the same.
        cells = (([16, 20, 200, 30], "keep"),)
        d = doc(win("caption", [8, 12, 208, 40], rows=[row(20, *cells)]))
        lines = [line(0, 18, 21, "ぼうけんのはじまり")]
        [g] = self.group(lines, d)
        self.assertEqual(g["lines"], [0])
        stats = G.prepare(d, lines)[3]
        self.assertEqual((stats["keep_refused"], stats["kept_cells"]), (1, 0))

    def test_a_keep_over_latin_is_left_as_drawn(self):
        cells = (([16, 20, 60, 30], "keep"), ([60, 20, 200, 30], "value"))
        d = doc(win("panel", [8, 12, 208, 40], rows=[row(20, *cells)]))
        lines = [line(0, 18, 21, "HP"), line(1, 70, 21, "120")]
        self.assertEqual(self.group(lines, d, japanese=False), [])  # nothing to write

    def test_marks_keep_their_guard(self):
        marks = [{"rect": [0, 0, 60, 12], "cls": "label_keep", "framed": False, "confidence": 0.9, "source": "taught"},
                 {"rect": [100, 0, 200, 12], "cls": "label_keep", "framed": False, "confidence": 0.9, "source": "taught"}]
        d = D.document(SIZE, [], "taught", marks)
        lines = [line(0, 2, 2, "LV"), line(1, 110, 2, "まほう")]
        groups = self.group(lines, d, japanese=False)
        self.assertEqual([g["lines"] for g in groups], [[1]])  # the Japanese under a mark is written
        self.assertEqual(G.prepare(d, lines)[3]["marks_refused"], 1)

    def test_a_line_across_two_text_cells_is_two_blocks(self):
        cells = (([16, 20, 100, 30], "text"), ([100, 20, 200, 30], "text"))
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, *cells)]))
        l = line(0, 18, 21, "あいうえ")
        l["chars"] = chars_of(18, 21, "あい") + chars_of(104, 21, "うえ")
        l["box"] = [18, 21, 104 + 16 - 18, 8]
        groups = self.group([l], d)
        self.assertEqual(len(groups), 2)

    def test_a_known_kind_lays_its_rows_over_more_lines(self):
        # Taught on a shop of three items (name, price); seen again with five.
        rows = [row(20 + 16 * k, ([16, 20 + 16 * k, 100, 30 + 16 * k], "name"), ([120, 20 + 16 * k, 160, 30 + 16 * k], "value"),
                    h=10) for k in range(3)]
        d = doc(win("menu_list", [8, 12, 208, 120], rows=rows, relay=True))
        lines = [line(k, 18, 21 + 16 * k, "やくそう") for k in range(5)] + [line(5 + k, 122, 21 + 16 * k, "１０") for k in range(5)]
        groups = self.group(lines, d)
        self.assertEqual(sorted(g["lines"] for g in groups), [[0], [1], [2], [3], [4]])
        self.assertTrue(all(g["slot"]["rect"][2] == 120 - G.GAP for g in groups))  # the price column kept

    def test_the_provider_document_is_not_changed(self):
        cells = (([16, 20, 200, 30], "keep"),)
        d = doc(win("caption", [8, 12, 208, 40], rows=[row(20, *cells)]))
        before = D.dumps(d)
        self.group([line(0, 18, 21, "たいとる")], d)
        self.assertEqual(D.dumps(d), before)

    def test_version_1_works_as_before(self):
        regions = R.screen(SIZE, [R.region([8, 150, 248, 216], "menu_list", True)], "truth")
        lines = [line(k, 20, 160 + 12 * k, "どうぐ") for k in range(3)]
        [g] = self.P.group(lines, japanese=False, regions=regions)
        self.assertNotIn("slot", g)  # version 1's list window: one block, as brick 4 left it
        self.assertEqual(g["lines"], [0, 1, 2])

    def test_kana_read_only_by_meikiocr_is_a_misread_with_the_paddle_guard(self):
        # Guard 2 asks a second reader: pad inputs MeikiOCR reads as kana, PaddleOCR as signs.
        cells = (([16, 20, 90, 30], "text"), ([16, 30, 90, 40], "keep"))
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, *cells, h=20)]))
        inputs = dict(line(1, 18, 31, "メング"), paddle="144+A", vision="")
        lines = [line(0, 18, 21, "わざ"), inputs]
        self.assertEqual(len(self.group([dict(l) for l in lines], d)), 2)  # the default: MeikiOCR alone
        G.GUARD = "paddle"
        self.addCleanup(setattr, G, "GUARD", "meiki")
        groups = self.group(lines, d)
        self.assertEqual([g["lines"] for g in groups], [[0]])  # the inputs left as drawn
        self.assertEqual(G.prepare(d, [line(0, 18, 21, "わざ"), inputs])[3]["keep_refused"], 0)

    def test_without_a_second_reading_japanese_stays_text(self):
        cells = (([16, 20, 200, 30], "keep"),)
        d = doc(win("caption", [8, 12, 208, 40], rows=[row(20, *cells)]))
        lone = dict(line(0, 18, 21, "メング"), paddle="", vision="")  # the memory's lookup: MeikiOCR alone
        [g] = self.group([lone], d)
        self.assertEqual(g["lines"], [0])

    def test_list_rooms_do_not_overlap(self):
        d = doc(win("menu_list", [8, 12, 208, 100], text=[[16, 20, 120, 70]]))
        lines = [line(k, 18, 20 + 8 * k, "どうぐ", h=10) for k in range(3)]  # 10 pixels tall, 8 apart
        groups = sorted(self.group(lines, d), key=lambda g: g["y0"])
        for a, b in zip(groups, groups[1:]):
            self.assertLessEqual(a["slot"]["rect"][3], b["slot"]["rect"][1])
        self.assertEqual({g["slot"]["glyph"] for g in groups}, {10})  # one glyph height for the list


class Relay(unittest.TestCase):
    def test_pattern_and_relay(self):
        rows = [row(20 + 24 * k, ([16, 20 + 24 * k, 100, 42 + 24 * k], "text"), ([100, 32 + 24 * k, 180, 42 + 24 * k], "keep"),
                    h=22) for k in range(2)]
        w = win("menu_list", [8, 12, 208, 200], rows=rows, relay=True)
        lines = [{"index": k, "box": [18, 21 + 24 * k, 60, 8]} for k in range(6)] + \
            [{"index": 6 + k, "box": [104, 33 + 24 * k, 40, 8]} for k in range(6)]
        got = G.relaid(w, lines)
        self.assertEqual(len(got["rows"]), 6)  # six items of two lines each, the kept height 22
        self.assertEqual([c["role"] for c in got["rows"][0]["cells"]], ["text", "keep"])


def el(meiki, paddle=None, word=None, latin=None, piece=False, rule=False, entry=False):
    return {"readings": {"meiki": meiki, "paddle": meiki if paddle is None else paddle}, "word": word,
            "latin": latin, "piece": piece, "rule": rule, "entry": entry}


class Transcription(unittest.TestCase):
    """Kana given their reading, mechanically (docgroup.transcription)."""

    def test_the_table(self):
        t = G.transcription
        self.assertEqual([t(k) for k in "アカサタナハマヤラワン"], ["A", "KA", "SA", "TA", "NA", "HA", "MA", "YA", "RA", "WA", "N"])
        self.assertEqual([t(k) for k in "シチツフジヂヅヲ"], ["SHI", "CHI", "TSU", "FU", "JI", "JI", "ZU", "O"])
        self.assertEqual(t("マハハ"), "MAHAHA")
        self.assertEqual(t("まはは"), "MAHAHA")               # hiragana read as their katakana
        self.assertEqual((t("キャ"), t("シュ"), t("チョ"), t("ジャ")), ("KYA", "SHU", "CHO", "JA"))
        self.assertEqual((t("ファ"), t("ティ"), t("ヴァ")), ("FA", "TI", "VA"))
        self.assertEqual((t("ガ"), t("カ゛"), t("パ"), t("ハ゜")), ("GA", "GA", "PA", "PA"))  # a dakuten apart
        self.assertEqual((t("ッテ"), t("マッチ"), t("ッ")), ("TTE", "MATCHI", "TSU"))
        self.assertEqual((t("ラー"), t("トーキョー")), ("RAA", "TOOKYOO"))  # the long mark repeats the vowel
        self.assertEqual((t("ャ"), t("ァ")), ("YA", "A"))      # a grid's small kana alone
        self.assertEqual((t(""), t("  "), t("12"), t("ー")), (None, None, None, None))  # blanks: nothing

    def test_a_grid_row_cell_by_cell_and_a_typed_name_in_one(self):
        def chars(text, x0, step, w=8):
            return [{"char": ch, "box": [x0 + k * step, 40, w, 8]} for k, ch in enumerate(text)]
        row = G.transcribed_runs(chars("カキクケコ", 16, 16))     # columns 16 px apart, glyphs 8 wide
        self.assertEqual([r for _, r in row], ["KA", "KI", "KU", "KE", "KO"])
        self.assertEqual([c[0]["box"][0] for c, _ in row], [16, 32, 48, 64, 80])
        name = G.transcribed_runs(chars("マハハ", 16, 8))          # side by side: the name typed
        self.assertEqual([r for _, r in name], ["MAHAHA"])
        blank = G.transcribed_runs(chars("ア　ウ", 16, 16))       # a blank cell between: left out
        self.assertEqual([r for _, r in blank], ["A", "U"])

    def test_an_entry_screen(self):
        self.assertTrue(G.entry_screen(["ア イ ウ エ オ", "こんにちは"]))
        self.assertFalse(G.entry_screen(["ナニ？", "アイテム"]))       # two kana in order: a word, not a grid


class Content(unittest.TestCase):
    """Stage 5 on its own (docgroup.content): one of five answers and the branch that gave it."""

    def answer(self, *a, **k):
        got, why = G.content(el(*a, **k))
        self.assertIn(got, G.ANSWERS)
        self.assertTrue(why)
        return got

    def test_latin_letters_take_sonnets_answer(self):
        self.assertEqual(self.answer("START", word="keep", latin="word"), "translate")
        self.assertEqual(self.answer("GAMEBOY", word="background", latin="name"), "keep")
        self.assertEqual(self.answer("HP 120", word="translate", latin="code"), "keep")
        self.assertEqual(self.answer("IIIL", latin="not_text"), "not_text")
        self.assertEqual(self.answer("SOPEROAN", word="keep", latin="japanese"), "translate")  # kana read as Latin

    def test_latin_letters_without_sonnets_answer(self):
        self.assertEqual(self.answer("NEW GAME", word="keep"), "translate")       # a Latin word
        self.assertEqual(self.answer("SCORE", word="background"), "translate_discreetly")
        self.assertEqual(self.answer("LV 12", word="translate"), "keep")          # figures, an abbreviation
        self.assertEqual(self.answer("IIIL"), "keep")                             # no vowel: no word

    def test_the_rules_question_tells_latin_letters_by_the_cell(self):
        """Under the question that carries the owner's rule, a Latin name or abbreviation is kept
        by its cell's class; a text cell leaves a word from a figure to the readings."""
        self.assertEqual(self.answer("Freege", word="keep", rule=True), "keep")      # a name, kept
        self.assertEqual(self.answer("Freege", word="keep"), "translate")             # the older question
        self.assertEqual(self.answer("NEW GAME", word="translate", rule=True), "translate")
        self.assertEqual(self.answer("26", word="translate", rule=True), "keep")      # a figure in a text cell
        self.assertEqual(self.answer("IIII", word="not_text", rule=True), "not_text")
        self.assertEqual(self.answer("SCORE", word="background", rule=True), "translate_discreetly")
        # Sonnet's own Latin answer, where given, still decides.
        self.assertEqual(self.answer("START", word="keep", latin="word", rule=True), "translate")

    def test_sonnet_says_transcribe(self):
        # On a screen with a kana grid: the grid's rows and the name typed are transcribed.
        self.assertEqual(self.answer("ナニヌネノ", word="transcribe", entry=True), "transcribe")
        self.assertEqual(self.answer("マハハ", word="transcribe", entry=True), "transcribe")
        # Elsewhere a character's name goes to the translator as a name (フリオニール: Firion).
        got, why = G.content(el("フリオニール", word="transcribe"))
        self.assertEqual((got, why), ("translate", G.NAME_WHY))
        # The rule's question with clause 6 (v5) says so itself: a name cell.
        e = dict(el("フリオニール", word="translate", rule=True), cell="name")
        self.assertEqual(G.content(e), ("translate", G.NAME_WHY))
        self.assertEqual(G.content(dict(e, rule=False))[1], "Sonnet says translate, Japanese seen")
        # On the screen where the names are chosen, the name cell is the name being typed.
        self.assertEqual(G.content(dict(e, entry=True))[0], "transcribe")
        self.assertEqual(self.answer("...", paddle="", word="transcribe"), "keep")    # nothing Japanese read

    def test_one_reader_alone_with_no_japanese_is_enough_for_the_latin_class(self):
        self.assertEqual(self.answer("12", paddle="", word="translate"), "keep")
        # Two readers disagreeing (one sees kana): not the Latin class, the document decides.
        self.assertEqual(self.answer("12", paddle="ロ", word="translate"), "translate")

    def test_the_documents_word_as_it_is(self):
        self.assertEqual(self.answer("はい", word="translate"), "translate")
        self.assertEqual(self.answer("はい", word="keep"), "keep")              # a keep over Japanese is honoured
        self.assertEqual(self.answer("はい", word="not_text"), "not_text")
        self.assertEqual(self.answer("かんばん", word="background"), "translate_discreetly")
        self.assertEqual(self.answer("ー・", word="translate"), "keep")          # translate, no Japanese seen

    def test_where_the_document_is_silent_both_readers_see_japanese(self):
        self.assertEqual(self.answer("はい"), "translate")
        self.assertEqual(self.answer("はい", paddle="14"), "keep")
        self.assertEqual(self.answer("はい", paddle=""), "keep")  # PaddleOCR read nothing there
        # PaddleOCR not run (the memory's lookup): MeikiOCR alone, so the lookup groups at least
        # what the full reading will.
        self.assertEqual(G.content({"readings": {"meiki": "はい", "paddle": None}})[0], "translate")
        # A piece has only MeikiOCR's reading of its own: one reader, never both.
        self.assertEqual(self.answer("はい", piece=True), "keep")
        self.assertEqual(self.answer("はい", piece=True, word="translate"), "translate")

    def test_a_kana_grid_kept_by_sonnet_is_transcribed(self):
        self.assertEqual(self.answer("らりるれろ", word="keep"), "transcribe")
        self.assertEqual(self.answer("サタナハマヤラ", word="keep"), "transcribe")  # the column heads
        self.assertEqual(self.answer("ナニスネノ", word="keep"), "transcribe")      # a reader's slip
        self.assertEqual(self.answer("らりるれろ", word="translate"), "translate")   # only where Sonnet keeps
        self.assertEqual(self.answer("メング", paddle="144+A", word="keep"), "keep")  # pad inputs read as kana
        self.assertEqual(self.answer("やくそう", word="keep"), "keep")

    def test_the_documents_word_at_a_point(self):
        rows = [row(20, ([16, 20, 90, 30], "text"), ([120, 20, 160, 30], "value"))]
        d = doc(win("menu_list", [8, 12, 208, 100], rows=rows),
                marks=[{"rect": [10, 150, 60, 160], "cls": "background_text", "framed": False, "confidence": 1,
                        "source": "taught"}])
        placed = G.places(d)
        self.assertEqual(G.word_at(placed, (20, 25))[0], "translate")
        self.assertEqual(G.word_at(placed, (130, 25))[0], "keep")
        self.assertEqual(G.word_at(placed, (100, 60))[0], "translate")       # the window itself
        self.assertEqual(G.word_at(placed, (20, 155))[0], "background")
        self.assertEqual(G.word_at(placed, (240, 200)), (None, None))


class ContentHook(unittest.TestCase):
    """Stage 5 in the hook: lines cut at kept places, each piece decided, a Latin word written."""

    @classmethod
    def setUpClass(cls):
        from palimpsest import pipeline
        cls.P = pipeline.Pipeline

    def group(self, lines, d):
        return self.P.group(lines, japanese=True, regions=d, seen=[])

    def test_a_keep_over_japanese_is_kept(self):
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 90, 30], "keep"))]))
        self.assertEqual(self.group([line(0, 18, 21, "てがみ")], d), [])

    def test_a_grid_row_is_transcribed_cell_by_cell(self):
        """A row of a name-entry grid Sonnet keeps (a run of the kana table): one block per cell,
        each with its reading, given as the answer with no model call; the typed name in one."""
        from palimpsest import pipeline
        d = dict(doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 200, 30], "keep")),
                                                               row(40, ([16, 40, 200, 50], "transcribe"))])),
                 question="rule")
        grid = line(0, 18, 21, "カキクケコ")
        grid["chars"] = chars_of(18, 21, "カキクケコ", w=8)
        for k, c in enumerate(grid["chars"]):
            c["box"][0] = 18 + 16 * k               # one column every 16 pixels
        grid["box"] = [18, 21, 16 * 4 + 8, 8]
        typed = line(1, 18, 41, "マハハ")
        got = self.group([grid, typed], d)
        self.assertEqual([g["transcription"] for g in got], [["KA"], ["KI"], ["KU"], ["KE"], ["KO"], ["MAHAHA"]])
        self.assertEqual([g["x0"] for g in got[:5]], [18, 34, 50, 66, 82])
        answers = pipeline.transcribed_answers(got)
        self.assertEqual(answers[got[0]["block"]]["translation_lines"], ["KA"])
        self.assertEqual(len({g["block"] for g in got}), 6)
        # The same name with no kana grid on the screen: a character's name, to the translator.
        [g] = self.group([line(1, 18, 41, "マハハ")], d)
        self.assertTrue(g["name"])
        self.assertNotIn("transcription", g)

    def test_a_latin_word_sonnet_calls_a_word_is_written(self):
        d = D.check(dict(doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 90, 30], "keep"))])),
                         latin=[{"rect": [16, 20, 90, 30], "cls": "word"}]))
        [g] = self.group([line(0, 18, 21, "START")], d)
        self.assertEqual(g["lines"], [0])
        d["latin"][0]["cls"] = "name"
        self.assertEqual(self.group([line(0, 18, 21, "START")], d), [])

    def test_a_name_and_its_pad_inputs_are_two_pieces(self):
        cells = (([16, 20, 90, 30], "text"), ([96, 20, 150, 30], "keep"))
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, *cells)]))
        l = line(0, 18, 21, "わざ↓↘→Ｐ")
        l["chars"] = chars_of(18, 21, "わざ") + chars_of(100, 21, "↓↘→Ｐ")
        l["box"] = [18, 21, 150 - 18, 8]
        lines = [l]
        [g] = self.group(lines, d)
        self.assertEqual(g["lines"], [0])
        by = {x["index"]: x for x in lines}
        self.assertEqual(by[0]["meiki"], "わざ")
        self.assertEqual(by[0]["content"], "translate")
        self.assertEqual(by[1]["content"], "keep")
        kept = G.prepare(d, [dict(l, chars=chars_of(18, 21, "わざ") + chars_of(100, 21, "↓↘→Ｐ"), box=[18, 21, 132, 8],
                                  meiki="わざ↓↘→Ｐ")], lambda x: True)[4]
        self.assertEqual(kept, [[100, 21, 32, 8]])  # the inputs, put back after the erasing

    def test_sonnet_asked_about_the_latin_runs(self):
        import numpy as np
        from palimpsest import latinask
        d = doc(win("menu_list", [8, 12, 208, 100], rows=[row(20, ([16, 20, 90, 30], "keep")),
                                                          row(40, ([16, 40, 90, 50], "keep"))]))
        asked = []

        def ask(frame, runs):
            asked.append(runs)
            return ["word" if r["text"] == "START" else "name" for r in runs]
        G.LATIN_ASK = ask
        self.addCleanup(setattr, G, "LATIN_ASK", None)
        lines = [line(0, 18, 21, "START"), line(1, 18, 41, "SEGA"), line(2, 18, 61, "はい")]
        groups = self.P.group(lines, japanese=True, frame=np.zeros((224, 256, 3), np.uint8), regions=d, seen=[])
        self.assertEqual([r["text"] for r in asked[0]], ["START", "SEGA"])  # one call, the Latin runs only
        self.assertEqual(asked[0][0]["rect"], [18, 21, 58, 29])
        self.assertEqual(sorted(i for g in groups for i in g["lines"]), [0, 2])
        # The question names the runs as read, in the enlarged image's pixels; the answer by number.
        q, k = latinask.question(np.zeros((224, 256, 3), np.uint8), asked[0])
        self.assertIn('1. rect "54 63 174 87", read "START"', q["text"])
        self.assertEqual(latinask.answers_of({"answers": [{"n": 2, "answer": "name"}, {"n": 9, "answer": "word"}]}, 2),
                         [None, "name"])

    def test_scenery_is_translated_discreetly(self):
        d = doc(marks=[{"rect": [10, 150, 100, 160], "cls": "background_text", "framed": False, "confidence": 1,
                        "source": "taught"}])
        [g] = self.group([line(0, 12, 151, "かんばん")], d)
        self.assertTrue(g.get("discreet"))

    def test_outside_the_document_one_reader_is_not_enough(self):
        d = doc(win("dialogue", [8, 150, 248, 216], text=[[20, 160, 200, 200]]))
        alone = line(0, 20, 20, "はい")
        alone["paddle"] = "13"
        self.assertEqual(self.group([alone], d), [])
        self.assertEqual(len(self.group([line(0, 20, 20, "はい")], d)), 1)


class Measured(unittest.TestCase):
    """Stage 5 against the measure it comes from (the rule with
    Sonnet asked about Latin letters), on every element of the owner's still stills: the same
    answer, but where the measure listens to Haiku's "background" (Sonnet's word alone here) and
    the name-entry grids (transcribed here, kept by the measure). Skipped without the data."""

    def test_the_same_answers_as_the_measure(self):
        from pathlib import Path
        if not (Path(__file__).resolve().parents[1] / "spikes" / "content-truth").is_dir():
            self.skipTest("a measure kept in a private spike")
        import json
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spikes" / "regression-bench"))
        from test_heldout import ROOT, data_folder
        folder = data_folder() / "content-truth"
        if not (folder / "elements.json").exists() or not (folder / "latin-judge.json").exists():
            self.skipTest("no content-truth data")
        sys.path.insert(0, str(ROOT / "spikes" / "content-truth"))
        import measure
        elements = json.loads((folder / "elements.json").read_text(encoding="utf-8"))["elements"]
        judge = json.loads((folder / "latin-judge.json").read_text(encoding="utf-8"))["answers"]
        to = {"translate": "translate", "background": "translate_discreetly", "keep": "keep", "not_text": "not_text",
              "leave": "keep"}
        differ, grids = [], 0
        for e in elements:
            f = measure.features(e, {}, {}, measure.PORTABLE)
            latin = (judge.get(e["id"]) or {}).get("answer")
            if latin:
                f["latin_judge"] = latin
            want = to[measure.rule_latin_judge(f, measure.DEFAULT)]
            got, _ = G.content({"readings": e["readings"], "piece": e["whole_line"],
                                "word": e["models"]["sonnet"]["word"], "latin": latin})
            if got == "transcribe":
                grids += 1
                self.assertEqual(want, "keep", e["id"])
            elif got != want and {got, want} != {"translate", "translate_discreetly"}:
                differ.append((e["id"], want, got))
        self.assertEqual(differ, [])
        self.assertGreater(grids, 100)


if __name__ == "__main__":
    unittest.main()
