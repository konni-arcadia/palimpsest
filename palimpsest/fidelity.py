# SPDX-License-Identifier: AGPL-3.0-only
"""A local check that a translation adds no name the screen does not show.

The translator knows many games and may write what it knows into the translation: a character
the text leaves unnamed gets named. Every name in a translation (a capitalised word that does
not open a sentence) must be found in what the player has seen: Latin text in the OCR readings,
a run of kana with the same consonants (Delita and ディリータ both give t r t), here or in the
Japanese of the session's earlier screens. Kanji are not read, so a name written only in kanji
is flagged as well.
"""

import itertools
import re
import unicodedata

WORD = re.compile(r"[^\W\d_]+")
KANA = re.compile(r"[ァ-ヺーぁ-ゖ]+")
OPENERS = set(".!?…:;«»\"“”‘'(-—–「『<[▶▷►・*＊0123456789")  # a capital after these opens a sentence or an item

# Consonant class of each kana; voicing is ignored, since the OCR drops and adds dakuten.
ROWS = {
    "k": "カキクケコガギグゲゴヵヶ", "s": "サシスセソザジズゼゾヂヅ", "t": "タチツテトダデド",
    "n": "ナニヌネノンマミムメモ", "h": "ハヒフヘホバビブベボパピプペポヴ", "r": "ラリルレロ",
}
KANA_CLASS = {k: c for c, ks in ROWS.items() for k in ks}

# The same classes for Latin letters; vowels, y and w carry none.
LATIN_CLASS = {**dict.fromkeys("kgq", "k"), **dict.fromkeys("szj", "s"), **dict.fromkeys("td", "t"),
               **dict.fromkeys("nm", "n"), **dict.fromkeys("hbpfv", "h"), **dict.fromkeys("rl", "r")}
VOWELS = set("aeiouy")
# Capitalised whatever they translate: forms of address (お父様, 陛下) and English I.
TITLES = {"I", "Père", "Mère", "Maître", "Sire", "Seigneur", "Majesté", "Altesse", "Dieu", "Roi", "Reine",
          "Prince", "Princesse", "Monsieur", "Madame", "Mademoiselle", "Father", "Mother", "Master", "Lord",
          "Lady", "Sir", "Majesty", "Highness", "God", "King", "Queen", "Princess"}


def collapse(s):
    return "".join(c for c, _ in itertools.groupby(s))


def kana_skeleton(text):
    """Consonant classes of a kana run, katakana or hiragana."""
    kata = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)
    return collapse("".join(KANA_CLASS.get(c, "") for c in kata))


def latin_skeletons(word):
    """The consonant classes a Latin name may come from, a few spellings at most: ch is t
    (チ) or s (シャ), and an r after a vowel may stand for a long vowel (Edgar, エドガー)."""
    w = unicodedata.normalize("NFKD", word.lower())
    w = "".join(c for c in w if c.isascii() and c.isalpha())
    if w[:2] in ("kn", "wr", "gn"):
        w = w[1:]  # silent first letter (Knight, ナイト)
    out = [""]
    i = 0
    while i < len(w):
        two, c, nxt = w[i:i + 2], w[i], w[i + 1:i + 2]
        if two in ("sh", "ts", "th", "ph", "ck", "qu", "ch", "gh"):
            alts = {"sh": ["s"], "ts": ["t"], "th": ["t", "s"], "ph": ["h"], "ck": ["k"], "qu": ["k"],
                    "ch": ["t", "s", "k"], "gh": [""]}[two]
            i += 2
        elif c == "c":
            alts = ["s"] if nxt in ("e", "i", "y") else ["k"]
            i += 1
        elif c == "x":
            alts = ["ks"]
            i += 1
        elif c == "r" and i and w[i - 1] in VOWELS and nxt not in VOWELS:
            alts = ["r", ""]
            i += 1
        else:
            alts = [LATIN_CLASS.get(c, "")]
            i += 1
        out = [o + a for o in out for a in alts][:16]
    return {collapse(o) for o in out}


def names(text):
    """Capitalised words of a line of translation that do not open a sentence."""
    out = []
    for m in WORD.finditer(text):
        w = m.group()
        if not w[0].isupper() or len(w) < 2 or w in TITLES or w.isupper() and len(w) < 4:
            continue
        before = text[:m.start()].rstrip()
        if before and before[-1] in "'’" and len(before) > 1 and before[-2].isalpha():
            before = "x"  # an elision (d'Ivalice) is inside a sentence
        if not before or before[-1] in OPENERS:
            continue
        out.append(w)
    return out


def seen(name, texts):
    """Whether a name is written in Latin letters in texts, or matches a run of kana there."""
    low = name.lower()
    if any(low in t.lower() for t in texts):
        return True
    # A name may be cut by a line break or a space on screen (シルヴァ ラント).
    runs = {kana_skeleton(r) for t in texts for r in KANA.findall(re.sub(r"\s+", "", t))}
    runs.discard("")
    sks = latin_skeletons(name)
    if not any(sks):
        return True  # vowels only (Yu, Aya's placeholders): nothing to compare
    return any(sk and any(sk in r for r in runs) for sk in sks)


def added_names(blocks, readings, history):
    """{block: [names]} for names in translations found neither on the screen nor in the
    session's earlier screens. blocks are the translator's answer; readings every OCR text of
    the screen; history the session's {"japanese", "translation"} entries."""
    # Earlier translations do not count: a name added there would pass on every later screen.
    known = list(readings) + [b.get("japanese", "") for b in blocks] + [h["japanese"] for h in history]
    out = {}
    for b in blocks:
        if b.get("keep"):
            continue
        words = [w for t in b["translation_lines"] for w in WORD.findall(t) if len(w) > 1]
        if sum(w[0].isupper() for w in words) * 2 >= len(words):
            continue  # menus, labels and capitals: every word starts with one
        found = [n for t in b["translation_lines"] for n in names(t)]
        miss = [n for n in dict.fromkeys(found) if not seen(n, known)]
        if miss:
            out[b["block"]] = miss
    return out
