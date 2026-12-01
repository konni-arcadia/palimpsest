# SPDX-License-Identifier: AGPL-3.0-only
"""A per-game glossary: the same term written the same way on every screen.

The translator lists in its answer the terms of the screen a game repeats (names, places,
items, skills, classes, stats, menu commands), each with the translation it used and one short
form for tight places. The first translation of a term is kept, in a JSON file next to the
game's memory, and given back with the next requests whose screen shows the term: only those,
so the request stays small.

The file is meant to be edited by hand: {term: {translation, short, by, confidence, screens}},
`term` the source text as on screen (Japanese, or English for an English game), `short` the one
abbreviation for places where the full form does not fit ("" for none), `by` who chose it
("api"; anything else, such as "owner", "player" or "official", is never changed by the
translator), `confidence` how sure that is (the translator's grows with the screens listing the
term; a person's is 1), `screens` how many answers listed it. A term can be seeded with only its
translation. In a seed (seed.py), the glossary is the section `glossary.<target>` of the game's
`game.json`; on saving, an entry someone else changed in the file meanwhile (the settings page)
wins over the translator's.
"""

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

MINE = ("api",)  # who the translator is: entries chosen by anyone else are theirs to change
LATIN = re.compile(r"^[\x00-\x7f]+$")
MOST = 40  # terms given with one request at most, the longest first
NEAR_FROM = 4  # the shortest term found with one character read wrong
# A name written as a block of its own: katakana (a person, a creature, a place), with at most
# one kanji after it that says what kind of place (タツマイリ村, ノーウェア島).
NAME = re.compile(r"^[\u30a1-\u30fa\u30fc\u30fb]{2,10}[村町島山森城国]?$")
# The consonants a katakana is heard with, as Latin letters are compared (KANA_SOUND): the
# vowels, h and y left out, which romanizations disagree on (Ryuka / Lucas, Hookuai / Hawkeye),
# w only before a vowel (ワ, ウェ: Hinawa, Nowhere).
KANA_ROWS = {"k": "カキクケコ", "g": "ガギグゲゴ", "s": "サシスセソザズゼゾヅツ", "j": "ジヂ", "t": "タチテト",
             "d": "ダデド", "n": "ナニヌネノン", "f": "フ", "b": "バビブベボヴ", "p": "パピプペポ", "m": "マミムメモ",
             "r": "ラリルレロ", "w": "ワヲ"}
KANA_SOUND = {k: c for c, row in KANA_ROWS.items() for k in row}
SEEN_KEPT = 200  # katakana words met in play kept for a later search of the game's names (names.py)
SOUNDS_LIKE = 0.65  # the share of consonants a name's translation and its kana must have in common


def norm(text):
    """A term or a reading as compared: no spaces, line breaks or marks, Latin in lower case."""
    return re.sub(r"[\s⟦⟧|]+", "", text or "").lower()


def near(term, reading):
    """Whether `reading` holds `term` with one character read wrong (きずくすり for きずぐすり)."""
    n = len(term)
    if len(reading) < n or sum(c in reading for c in set(term)) < len(set(term)) - 1:
        return False
    return any(sum(a != b for a, b in zip(term, reading[i:i + n])) <= 1 for i in range(len(reading) - n + 1))


def confidence(e):
    """How sure an entry is: a person's choice 1, the translator's from 0.5 up with each screen
    that listed it again, an official name as given."""
    if e.get("by", "api") not in MINE:
        return e.get("confidence", 1.0)
    return round(min(0.9, 0.5 + 0.1 * (e.get("screens", 1) - 1)), 2)


class Glossary:
    def __init__(self, path=None, seed=None, target=None):
        self.path = Path(path) if path else None
        self.seed, self.target = seed, target
        self.terms = {}
        if self.seed is not None:
            self.terms = dict(self.seed.read().get("glossary", {}).get(target, {}))
        elif self.path and self.path.exists():
            self.terms = json.loads(self.path.read_text(encoding="utf-8"))
        self.dirty = False
        self.seen = {}  # katakana words met in play that no term covers, and on how many screens
        self.learnt = {}  # term: the server's screen number it was learnt at, this run (`learn`)

    @classmethod
    def in_seed(cls, seed, target):
        return cls(seed=seed, target=target)

    @classmethod
    def of(cls, folder, label, target):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
        return cls(Path(folder) / f"{name}.{target}.glossary.json")

    def on_screen(self, readings):
        """The terms whose source text shows in one of the screen's readings, the longest first,
        at most MOST: [(term, entry)]."""
        seen = [norm(r) for r in readings if r]
        spaced = " ".join(" ".join(re.findall(r"\w+", (r or "").lower())) for r in readings)
        found = []
        for term, e in list(self.terms.items()):  # the settings page may change it meanwhile
            if not e.get("translation"):
                continue
            t = norm(term)
            if not t:
                continue
            if LATIN.match(term):
                # A Latin term must stand as whole words: "HP" is not the end of "SHP".
                words = " ".join(re.findall(r"\w+", term.lower()))
                hit = bool(words) and re.search(r"(^| )" + re.escape(words) + r"( |$)", spaced)
            else:
                # One character read wrong allowed from 4 on: a 3-kana name one off is another
                # word too often (a name ビリー in メモリー).
                hit = any(t in s or len(t) >= NEAR_FROM and near(t, s) for s in seen)
            if hit:
                if not e.get("met"):  # seen in play: the settings page may show it (no spoiler)
                    e["met"], self.dirty = True, True
                kept = e.get("variant_of")
                if kept in self.terms:  # a variant (consolidate.py) is given as its main term
                    term, e = kept, self.terms[kept]
                if all(t != term for t, _ in found):
                    found.append((term, e))
        found.sort(key=lambda te: -len(norm(te[0])))
        return found[:MOST]

    def met(self):
        """The entries met in play, for the settings page: a glossary prepared ahead names what
        the player has not reached yet."""
        return {t: e for t, e in self.terms.items() if e.get("met")}

    def choose(self, term, translation, short="", who="player"):
        """A person's entry: it wins over the translator's and is never changed by it; an empty
        translation removes the term (the translator may list it again)."""
        if translation.strip():
            self.terms[term] = {**self.terms.get(term, {}), "translation": translation.strip(), "short": short.strip(),
                                "by": who, "confidence": 1.0, "met": True}
            self.terms[term].pop("kana_for_kana", None)
        else:
            self.terms.pop(term, None)
        if self.seed is not None:
            entry = self.terms.get(term)
            def change(data):
                there = data.setdefault("glossary", {}).setdefault(self.target, {})
                if entry is None:
                    there.pop(term, None)
                else:
                    there[term] = entry
            self.seed.update(change)
        else:
            self.dirty = True
            self.save()

    def consolidate(self):
        """The end-of-session pass (consolidate.py): variants merged, names spelt kana by kana
        marked. Returns (merged, marked) and saves."""
        from palimpsest import consolidate
        merged, marked = consolidate.consolidate(self.terms)
        if merged or marked:
            self.dirty = True
            self.save()
        return merged, marked

    def learn(self, terms, seq=None):
        """Keeps the terms of an answer ([{japanese, translation, short}]): a new term with its
        translation; for a term the translator chose before, a short form if it had none, and
        one more screen. What anyone else chose stays as it is. `seq`: the answer's screen
        number in this run (the server's translations in flight): a term the translator gave
        first on a later screen, whose answer came before this one's, takes this earlier
        screen's words, as if the answers had come in screen order."""
        learnt = self.learnt
        for t in terms or []:
            term, full = (t.get("japanese") or "").strip(), (t.get("translation") or "").strip()
            short = (t.get("short") or "").strip()
            if not term or not full or norm(term) == norm(full):
                continue  # a term left as it is (a logo, a name already in Latin letters) teaches nothing
            e = self.terms.get(term)
            if e is None:
                e = self.terms[term] = {"translation": full, "short": short if norm(short) != norm(full) else "",
                                        "by": "api", "screens": 1, "met": True}
                if seq is not None:
                    learnt[term] = seq
            elif seq is not None and e.get("by", "api") == "api" and e.get("screens") == 1 \
                    and learnt.get(term, -1) > seq:
                e.update(translation=full, short=short if norm(short) != norm(full) else "", screens=2)
                learnt[term] = seq
            else:
                e["screens"] = e.get("screens", 0) + 1
                if e.get("by", "api") == "api" and not e.get("short") and short and norm(short) != norm(e["translation"]):
                    e["short"] = short
            if e.get("by", "api") in MINE:
                e["confidence"] = confidence(e)
            self.dirty = True

    def meet(self, words):
        """Counts the katakana words of a screen no term covers (names.unknown); kept at the next
        save, in the seed's names state."""
        for w in words:
            self.seen[w] = self.seen.get(w, 0) + 1
        if words and self.seed is not None:
            self.dirty = True

    def save(self):
        if self.dirty and self.seed is not None:
            def change(data):
                there = data.setdefault("glossary", {}).setdefault(self.target, {})
                for term, e in list(self.terms.items()):
                    other = there.get(term)
                    if other is not None and other.get("by", "api") not in MINE:
                        # A person's entry or a name agreed in advance, written meanwhile, wins;
                        # that it was met in play since is kept (it unmasks it: names.py).
                        if e.get("met") and not other.get("met"):
                            other = there[term] = {**other, "met": True}
                        self.terms[term] = other
                    else:
                        there[term] = e
                if self.seen:
                    s = data.setdefault("names", {}).setdefault(self.target, {})
                    seen = s.setdefault("seen", {})
                    for w, n in self.seen.items():
                        seen[w] = seen.get(w, 0) + n
                    if len(seen) > SEEN_KEPT:
                        s["seen"] = dict(sorted(seen.items(), key=lambda kv: -kv[1])[:SEEN_KEPT])
                    self.seen.clear()
                for term, o in there.items():  # written by hand meanwhile: taken in
                    if term not in self.terms and o.get("by", "api") not in MINE:
                        self.terms[term] = o
            self.seed.update(change)
            self.dirty = False
        elif self.dirty and self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.terms, ensure_ascii=False, indent=1), encoding="utf-8")
            self.dirty = False


def letters(text):
    """Text without what is not a letter or a figure (marks, punctuation, spaces), but for the
    katakana's long vowel and middle dot."""
    return "".join(ch for ch in text or "" if unicodedata.category(ch)[0] in "LN" or ch in "ー・-'")


def consonants(text, kana=False):
    """The consonants a name is heard with, one per run: from katakana (KANA_SOUND), or from
    Latin letters spelled the ways romanizations differ (l as r, v as b, z as s, c as k or s,
    ph as f), without vowels, h or y, nor w but before a vowel."""
    if kana:
        text = re.sub(r"ウ(?=[ァィェォ])", "ワ", text)
        out = "".join(KANA_SOUND.get(ch, "") for ch in text)
    else:
        t = "".join(ch for ch in unicodedata.normalize("NFKD", text.lower()) if "a" <= ch <= "z")
        for a, b in (("ph", "f"), ("ck", "k"), ("qu", "k"), ("x", "ks")):
            t = t.replace(a, b)
        t = re.sub(r"c(?=[eiy])", "s", t).translate(str.maketrans("lvzcq", "rbskk"))
        out = re.sub(r"[aeiouhy]|w(?![aeiouh])", "", t)
    return re.sub(r"(.)\1+", r"\1", out)


def sounds_like(kana, latin):
    """Whether a translation is the katakana name written in Latin letters (any romanization,
    official or kana for kana): one of its words, or all of them, has SOUNDS_LIKE of the kana's
    consonants, all of them when the kana has only one. "Oui" for ハイ or "Force" for ツヨサ is a
    translation, not a name."""
    k = consonants(re.sub(r"[^\u30a1-\u30fa]", "", kana), kana=True)
    words = [w for w in latin.split() if w]
    if not k or not words:
        return False
    return any((c == k) if len(k) == 1 else SequenceMatcher(None, k, c).ratio() >= SOUNDS_LIKE
               for c in [consonants(w) for w in words] + [consonants("".join(words))] if c)


def names(blocks):
    """The names in an answer's blocks ([{japanese, translation_lines}]), as terms to learn: a
    block whose Japanese is a name alone (NAME: a speaker's tag, a name on a status panel, a
    place's sign) and whose translation is one line of at most three words starting with a
    capital that sounds like it (`sounds_like`: a katakana word translated, such as a menu's
    ハイ "Oui", is no name). Nothing is asked of the translator for it."""
    out = []
    for b in blocks or []:
        ja = letters(b.get("japanese"))
        lines = [t.strip() for t in b.get("translation_lines") or [] if t.strip()]
        if not NAME.match(ja) or len(lines) != 1 or b.get("keep"):
            continue
        tr = " ".join(w for w in (letters(w) for w in lines[0].split()) if w)
        if tr and tr[0].isupper() and len(tr.split()) <= 3 and sounds_like(ja, tr):
            out.append({"japanese": ja, "translation": tr, "short": ""})
    return out


def listed(found):
    """The glossary part of a request, or "" when no term is on screen."""
    if not found:
        return ""
    rows = [f"- {term} → {e['translation']}" + (f" (short: {e['short']})" if e.get("short") else "")
            for term, e in found]
    return "Glossary of this game, the terms on this screen as chosen before:\n" + "\n".join(rows)


JAPANESE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
QUOTES = re.compile(r"\s*[«“\"「『—:：]")


def speakers(blocks):
    """The speakers' plates of an answer's blocks, as terms to learn: a block whose Japanese opens
    with its speaker's name (`speaker`, 村長タロウ) and whose translation opens with a short
    capitalised name that sounds like the plate's katakana, on a line of its own or before the
    speech's opening quote ("Maire Taro « Qui es-tu ?"). A speaker given translated is taken from
    the Japanese's first line."""
    out = []
    for b in blocks or []:
        sp = letters(b.get("speaker"))
        if not JAPANESE.search(sp):  # the translator gave the plate translated: its Japanese line
            first = (b.get("japanese") or "").split("\n")[0].strip()
            sp = letters(first) if sp and not QUOTES.search(first) else ""
        lines = [t.strip() for t in b.get("translation_lines") or [] if t.strip()]
        if not sp or len(sp) > 12 or b.get("keep") or not lines or not letters(b.get("japanese")).startswith(sp):
            continue
        cut = QUOTES.search(lines[0])
        if cut and cut.start() > 0:
            tr = lines[0][:cut.start()]
        elif len(lines) > 1 and not cut:
            tr = lines[0]
        else:
            continue
        tr = " ".join(w for w in (letters(w) for w in tr.split()) if w)
        if tr and tr[0].isupper() and len(tr.split()) <= 3 and sounds_like(sp, tr):
            out.append({"japanese": sp, "translation": tr, "short": ""})
    return out

