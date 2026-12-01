# SPDX-License-Identifier: AGPL-3.0-only
"""The end-of-session pass over a game's glossary (glossary.py): plain computation, no model.

- **Variants of one term** are merged: the same text but for spaces or marks, one character
  read wrong (きずくすり for きずぐすり), or the same place written in kanji and in kana
  (タツマイリ村, タツマイリむら), when both have the same translation. The term listed on more
  screens stays; the other becomes its variant (`variant_of`), still found on screen.
- **Names spelt kana by kana** are marked (`kana_for_kana`): a katakana name whose translation
  is its plain romanization (Ryuka for リュカ, Roi for ロイ) may have an official spelling the
  translator did not know. The mark lowers its confidence and shows on the settings page; it
  changes nothing else (a game with no official release has no other spelling).
- **One term, two translations across languages** is not looked at: each language has its own.

Nothing chosen by a person (`by` other than the translator's) is merged away or marked.

    python consolidate.py GLOSSARY_OR_GAME_JSON... [--target fr] [--write]
"""

import json
import re
import sys
from pathlib import Path

from palimpsest.glossary import MINE, near, norm

# Katakana to plain romaji (Hepburn), enough to tell a name spelt kana by kana.
_K = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o", "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so", "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no", "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo", "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro", "ワ": "wa", "ヲ": "o", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go", "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do", "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po", "ヴ": "vu",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
}
_YOON = {"ャ": "a", "ュ": "u", "ョ": "o"}
# The kanji that say what kind of place a name is, and their readings in kana.
_PLACE = {"村": "むら", "町": "まち", "島": "しま", "山": "やま", "森": "もり", "城": "しろ", "国": "くに"}
KATAKANA = re.compile(r"^[ァ-ヺー・]{2,10}$")


def romaji(kana):
    out = ""
    for ch in kana:
        if ch in _YOON and out:
            base = out[:-1]  # the i of the kana before
            out = base + ("" if base.endswith(("sh", "ch", "j")) else "y") + _YOON[ch]
        elif ch == "ッ":
            out += "\0"  # doubles the next consonant
        elif ch == "ー":
            out += out[-1:] if out else ""
        elif ch in _K:
            r = _K[ch]
            out = out.replace("\0", r[0]) + r
        else:
            return None
    return out.replace("\0", "")


def loose(text):
    """Latin letters only, lower case, long vowels and doubled letters as one."""
    t = re.sub(r"[^a-z]", "", text.lower())
    t = t.replace("ou", "o").replace("uu", "u").replace("ei", "e")
    return re.sub(r"(.)\1+", r"\1", t)


def kana_for_kana(term, translation):
    if not KATAKANA.match(term):
        return False
    r = romaji(term.replace("・", ""))
    return bool(r) and loose(r) == loose(translation)


def place_variant(a, b):
    """タツマイリ村 and タツマイリむら: the same name, its kind written in kanji or in kana."""
    for kanji, kana in _PLACE.items():
        if a.endswith(kanji) and b == a[:-1] + kana or b.endswith(kanji) and a == b[:-1] + kana:
            return True
    return False


def same_term(a, b):
    na, nb = norm(a), norm(b)
    return na == nb or place_variant(na, nb) or len(na) >= 4 and len(na) == len(nb) and near(na, nb)


def consolidate(terms):
    """Changes `terms` ({term: entry}) in place; returns (merged [(variant, kept)], marked [term])."""
    merged, marked = [], []
    live = [t for t, e in terms.items() if not e.get("variant_of")]
    live.sort(key=lambda t: -terms[t].get("screens", 0))
    for i, kept in enumerate(live):
        if terms[kept].get("variant_of"):
            continue
        for other in live[i + 1:]:
            e, o = terms[kept], terms[other]
            if o.get("variant_of") or o.get("by", "api") not in MINE:
                continue
            if same_term(kept, other) and norm(e.get("translation")) == norm(o.get("translation")):
                o["variant_of"] = kept
                e["screens"] = e.get("screens", 0) + o.get("screens", 0)
                merged.append((other, kept))
    for term, e in terms.items():
        if e.get("by", "api") in MINE and not e.get("variant_of") and not e.get("kana_for_kana") \
                and kana_for_kana(term, e.get("translation", "")):
            e["kana_for_kana"] = True
            e["confidence"] = min(e.get("confidence", 0.5), 0.4)
            marked.append(term)
    return merged, marked


def main():
    write = "--write" in sys.argv
    target = sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "fr"
    files = [a for a in sys.argv[1:] if a.endswith(".json")]
    total = {"terms": 0, "merged": 0, "marked": 0}
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        terms = data.get("glossary", {}).get(target, {}) if f.endswith("game.json") else data
        merged, marked = consolidate(terms)
        total["terms"] += len(terms)
        total["merged"] += len(merged)
        total["marked"] += len(marked)
        print(f"{Path(f).name}: {len(terms)} terms; merged {merged}; kana for kana {marked}")
        if write:
            Path(f).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(total)


if __name__ == "__main__":
    main()
