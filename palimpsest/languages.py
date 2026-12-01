# SPDX-License-Identifier: AGPL-3.0-only
"""The languages a game can be translated into (the destination; the source is Japanese).

Each destination gives the translator's prompts their examples (how to shorten, which
abbreviations games use, which ones are not allowed, a glossary's short form, the two ways of
saying "you" when the language has them), the writer a
sample of running text to measure a font's width per character, and the letters beyond ASCII
its translations need, to check the fonts can draw them: a font lacking some is left out of
the writer's fonts for that language (`Pipeline.retarget`).

Every script is a destination: the eight languages with examples of their own, Chinese and
Korean with theirs, and the others from `_generic` (the prompts name the kind of words to use).
A character no font of the game's has is drawn in a fallback font (`families`: Fusion Pixel,
Ark Pixel, Unifont; Noto Sans, shaped by HarfBuzz, for the scripts whose letters combine);
Arabic is joined and right-to-left lines reordered in `palimpsest/draw/scripts.py`.

A destination is a setting (`--target`, on the home page): each one has its own memory,
scrolling lines and glossary per game (`<game>.<code>.json`); the glyph table reads the source,
so it is shared.
"""

import unicodedata
from pathlib import Path

from palimpsest.draw.scripts import FORMS  # noqa: E402  (erase-and-write)

DESTINATIONS = {
    "fr": dict(
        name="French",
        address="tu or vous",
        plain='(平地 in 4 characters: "Sol" or "Pré", not "Plaine")',
        abbreviations='(PV, Niv., Att., Déf., "Hache F" for an iron axe)',
        own='("Pl.", "Brig", "Bouc.")',
        short='("Ép. fer", "PV")',
        sample="Le pouvoir appelé magie disparut du monde, mais les hommes ont-ils oublié ?",
        letters="àâæçéèêëîïôœùûüÿÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸ«»’"),
    "en": dict(
        name="English",
        address="",
        plain='(平地 in 4 characters: "Land" or "Flat", not "Plains")',
        abbreviations='(HP, Lv, Atk, Def, "Mythril Sw" for a mythril sword)',
        own='("Pl.", "Swd", "Shld.")',
        short='("Mythril Sw", "HP")',
        sample="The power called magic vanished from the world, but have people forgotten it?",
        letters="’"),
    "es": dict(
        name="Spanish",
        address="tú or usted",
        plain='(平地 in 5 characters: "Campo" or "Llano", not "Llanura")',
        abbreviations='(PV, Nv., Atq., Def., "Hacha H" for an iron axe)',
        own='("Ll.", "Espd", "Escu.")',
        short='("Esp. hierro", "PV")',
        sample="El poder llamado magia desapareció del mundo, pero ¿lo han olvidado los hombres?",
        letters="áéíóúüñÁÉÍÓÚÜÑ¿¡«»’"),
    "de": dict(
        name="German",
        address="du or Sie",
        plain='(平地 in 4 characters: "Feld" or "Land", not "Ebene")',
        abbreviations='(LP, St., Ang., Abw., "Eis.Axt" for an iron axe)',
        own='("Eb.", "Schw", "Schi.")',
        short='("Eis.Schw.", "LP")',
        sample="Die Macht namens Magie verschwand aus der Welt, doch haben die Menschen sie vergessen?",
        letters="äöüßÄÖÜ„“‚‘»«’"),
    "it": dict(
        name="Italian",
        address="tu or Lei",
        plain='(平地 in 5 characters: "Campo" or "Prato", not "Pianura")',
        abbreviations='(PV, Liv., Att., Dif., "Ascia F" for an iron axe)',
        own='("Pi.", "Spd", "Scu.")',
        short='("Sp. ferro", "PV")',
        sample="Il potere chiamato magia scomparve dal mondo, ma gli uomini l'hanno forse dimenticato?",
        letters="àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ«»’"),
    "pt": dict(
        name="Portuguese",
        address="tu or você",
        plain='(平地 in 5 characters: "Campo" or "Prado", not "Planície")',
        abbreviations='(PV, Nv., Atq., Def., "Mach. F" for an iron axe)',
        own='("Pl.", "Espd", "Esc.")',
        short='("Esp. ferro", "PV")',
        sample="O poder chamado magia desapareceu do mundo, mas será que os homens o esqueceram?",
        letters="áâãàçéêíóôõúüÁÂÃÀÇÉÊÍÓÔÕÚÜ«»’"),
    "ru": dict(
        name="Russian",
        address="ты or вы",
        plain='(平地 in 4 characters: "Луг" or "Поле", not "Равнина")',
        abbreviations='(ОЗ, Ур., Атк., Защ., "Жел.топор" for an iron axe)',
        own='("Рав.", "Мч", "Щт.")',
        short='("Жел. меч", "ОЗ")',
        sample="Сила, называемая магией, исчезла из мира, но забыли ли о ней люди?",
        letters="абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ«»—…"),
    "el": dict(
        name="Greek",
        address="εσύ or εσείς",
        plain='(平地 in 5 characters: "Πεδίο" or "Αγρός", not "Πεδιάδα")',
        abbreviations='(ΖΩ, Επ., Επίθ., Άμ., "Σιδ.Τσεκ." for an iron axe)',
        own='("Πεδ.", "Σπθ", "Ασπ.")',
        short='("Σιδ. Σπαθί", "ΖΩ")',
        sample="Η δύναμη που λεγόταν μαγεία χάθηκε από τον κόσμο, μα την ξέχασαν άραγε οι άνθρωποι;",
        letters="αβγδεζηθικλμνξοπρσςτυφχψωάέήίόύώϊϋΐΰΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩΆΈΉΊΌΎΏΪΫ«»—…"),
}

# Printable ASCII, which every destination above writes with (Russian and Greek too: figures,
# punctuation, and the Latin letters of HP, Lv or a name kept as it is).
ASCII = "".join(chr(c) for c in range(0x21, 0x7f))


def letters(code):
    """The characters a destination's translations are written with."""
    return ASCII + DESTINATIONS[code]["letters"]


def lacking(writer, fonts, code):
    """Per font (path:size), the characters of destination `code` it cannot draw; fonts that
    draw them all are left out. `fonts` are PIL fonts, `writer` a write.Writer (its `missing`)."""
    out = {}
    for f in fonts:
        gone = "".join(ch for ch in letters(code) if writer.missing(f, ch))
        if gone:
            out[f"{Path(f.path).name}:{f.size}"] = gone
    return out


# Where a translation is in another script than Latin, the prompts' "Latin letters" for names
# become that script's (KEEP); Thai and Lao mark where a line may break.
SCRIPT_NOTE = """

The translation is written in {script}: where these instructions say Latin letters, write
a name in {script} the way {name} writes Japanese names, unless the screen itself writes
it in Latin letters. A name whose official translation is in Latin letters (Kaelin) is
written as {name} writes that name, every letter of it in {script}.{breaks}"""
# For a destination without examples of its own: the model knows it less well than English.
PLAIN_WORDS = """

{name} has no examples here: use the everyday words its speakers use, and where unsure of a
word, a more common one whose meaning is surely right rather than a rarer one."""
BREAKS = """ Put a zero-width space (U+200B) between words, which {name} writes without spaces:
it marks where a line may break."""


def _range(a, b):
    return "".join(chr(c) for c in range(a, b + 1) if unicodedata.name(chr(c), ""))


def _viet():
    base = "aăâeêioôơuưy"
    out = "đĐ" + base + base.upper()
    for v in base + base.upper():
        for tone in "\u0300\u0301\u0303\u0309\u0323":
            out += unicodedata.normalize("NFC", v + tone)
    return out


def _arabic(extra):
    """Arabic letters and the joined forms the writer draws them in (scripts.arabic)."""
    base = _range(0x0621, 0x064A) + extra + "،؛؟٠١٢٣٤٥٦٧٨٩"
    return base + "".join(f for ch in base for f in FORMS.get(ch, {}).values())


RUSSIAN = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ«»—…"

# Each script: a sentence of running text (the writer's width per character), its letters,
# whether it runs right to left. A language of it adds its own letters.
SCRIPTS = {
    "latin": dict(sample=DESTINATIONS["en"]["sample"], letters="’", rtl=False),
    "cyrillic": dict(sample=DESTINATIONS["ru"]["sample"], letters=RUSSIAN, rtl=False),
    "greek": dict(sample=DESTINATIONS["el"]["sample"], letters=DESTINATIONS["el"]["letters"], rtl=False),
    "armenian": dict(sample="Մոգություն կոչվող ուժը անհետացավ աշխարհից, բայց մարդիկ մոռացե՞լ են այն։",
                     letters=_range(0x0531, 0x0556) + _range(0x0561, 0x0587) + "։՞՛՜«»", rtl=False),
    "georgian": dict(sample="ძალა, რომელსაც მაგია ჰქვია, გაქრა სამყაროდან, მაგრამ დაივიწყეს ის ადამიანებმა?",
                     letters=_range(0x10D0, 0x10FA) + "„“«»", rtl=False),
    "hebrew": dict(sample="הכוח שנקרא קסם נעלם מהעולם, אבל האם בני האדם שכחו אותו?",
                   letters=_range(0x05D0, 0x05EA) + "״׳–", rtl=True),
    "arabic": dict(sample="القوة التي تسمى السحر اختفت من العالم، لكن هل نسيها الناس؟",
                   letters=_arabic(""), rtl=True),
    "thai": dict(sample="พลังที่เรียกว่าเวทมนตร์\u200bหายไป\u200bจาก\u200bโลก แต่\u200bผู้คน\u200bลืม\u200bมัน\u200bไป\u200bแล้ว\u200bหรือ",
                 letters=_range(0x0E01, 0x0E3A) + _range(0x0E40, 0x0E5B), rtl=False, spaceless=True),
    "lao": dict(sample="ພະລັງ\u200bທີ່\u200bເອີ້ນ\u200bວ່າ\u200bເວດມົນ\u200bຫາຍ\u200bໄປ\u200bຈາກ\u200bໂລກ ແຕ່\u200bຄົນ\u200bລືມ\u200bແລ້ວ\u200bບໍ",
                letters=_range(0x0E81, 0x0EDF), rtl=False, spaceless=True),
    "han_hans": dict(sample="被称为魔法的力量从世界上消失了，但人们已经忘记了吗？",
                     letters="，。！？：；“”‘’（）《》、…—·", rtl=False),
    "han_hant": dict(sample="被稱為魔法的力量從世界上消失了，但人們已經忘記了嗎？",
                     letters="，。！？：；「」『』（）《》、…—·", rtl=False),
    "hangul": dict(sample="마법이라 불리던 힘은 세상에서 사라졌지만, 사람들은 그것을 잊었을까?",
                   letters="“”‘’…·", rtl=False),
}
# Scripts whose letters combine or reorder: drawn in a Noto font that shapes them (HarfBuzz,
# palimpsest/draw/scripts.py), 10, 12 or 16 px. Name: (Noto font, first and last letter, sentence).
SHAPED = {
    "devanagari": ("NotoSansDevanagari", 0x0900, 0x097F,
                   "जादू कहलाने वाली शक्ति दुनिया से गायब हो गई, लेकिन क्या लोग उसे भूल गए?"),
    "bengali": ("NotoSansBengali", 0x0980, 0x09FF,
                "জাদু নামের শক্তি পৃথিবী থেকে হারিয়ে গেছে, কিন্তু মানুষ কি তা ভুলে গেছে?"),
    "gurmukhi": ("NotoSansGurmukhi", 0x0A00, 0x0A7F,
                 "ਜਾਦੂ ਕਹਾਉਣ ਵਾਲੀ ਸ਼ਕਤੀ ਦੁਨੀਆ ਤੋਂ ਗਾਇਬ ਹੋ ਗਈ, ਪਰ ਕੀ ਲੋਕ ਉਸਨੂੰ ਭੁੱਲ ਗਏ?"),
    "gujarati": ("NotoSansGujarati", 0x0A80, 0x0AFF,
                 "જાદુ નામની શક્તિ દુનિયામાંથી અદૃશ્ય થઈ ગઈ, પણ શું લોકો તેને ભૂલી ગયા?"),
    "oriya": ("NotoSansOriya", 0x0B00, 0x0B7F, "ଯାଦୁ ନାମକ ଶକ୍ତି ଦୁନିଆରୁ ହଜିଗଲା, କିନ୍ତୁ ଲୋକମାନେ କ'ଣ ତାହା ଭୁଲିଗଲେ?"),
    "tamil": ("NotoSansTamil", 0x0B80, 0x0BFF,
              "மந்திரம் என்ற சக்தி உலகிலிருந்து மறைந்தது, ஆனால் மக்கள் அதை மறந்துவிட்டார்களா?"),
    "telugu": ("NotoSansTelugu", 0x0C00, 0x0C7F, "మాయ అనే శక్తి ప్రపంచం నుండి మాయమైంది, కానీ ప్రజలు దాన్ని మరచిపోయారా?"),
    "kannada": ("NotoSansKannada", 0x0C80, 0x0CFF, "ಮಾಯೆ ಎಂಬ ಶಕ್ತಿ ಜಗತ್ತಿನಿಂದ ಮಾಯವಾಯಿತು, ಆದರೆ ಜನರು ಅದನ್ನು ಮರೆತರೇ?"),
    "malayalam": ("NotoSansMalayalam", 0x0D00, 0x0D7F,
                  "മാന്ത്രികം എന്ന ശക്തി ലോകത്തുനിന്ന് മാഞ്ഞുപോയി, പക്ഷേ ആളുകൾ അത് മറന്നോ?"),
    "sinhala": ("NotoSansSinhala", 0x0D80, 0x0DFF, "මායාව නම් බලය ලෝකයෙන් අතුරුදහන් විය, නමුත් මිනිසුන් එය අමතක කළාද?"),
    "khmer": ("NotoSansKhmer", 0x1780, 0x17FF,
              "អំណាច\u200bដែល\u200bហៅ\u200bថា\u200bវេទមន្ត\u200bបាន\u200bបាត់\u200bពី\u200bពិភពលោក"),
    "myanmar": ("NotoSansMyanmar", 0x1000, 0x109F,
                "မှော်\u200bဟု\u200bခေါ်\u200bသော\u200bစွမ်းအား\u200bသည်\u200bကမ္ဘာ\u200bမှ\u200bပျောက်ကွယ်\u200bသွား\u200bသည်"),
    "tibetan": ("NotoSerifTibetan", 0x0F00, 0x0FFF, "སྔགས་ཞེས་པའི་ནུས་པ་འཇིག་རྟེན་ནས་ཡལ་སོང་།"),
}
for _name, (_font, _a, _b, _sample) in SHAPED.items():
    SCRIPTS[_name] = dict(sample=_sample, letters=_range(_a, _b), rtl=False,
                          spaceless=_name in ("khmer", "myanmar", "tibetan"), shaped=_font)

# Scripts a Noto font draws at the game font's size, before Unifont (16 px only, too tall for an
# 8 px window). Thai and Lao are shaped by HarfBuzz (their marks placed); Arabic is joined by
# the writer into presentation forms, which Noto Sans Arabic has.
OUTLINE = {"armenian": "NotoSansArmenian", "georgian": "NotoSansGeorgian", "hebrew": "NotoSansHebrew",
           "arabic": "NotoSansArabic", "thai": "NotoSansThai", "lao": "NotoSansLao"}

for _s in SCRIPTS.values():
    _s["letters"] += "".join(sorted(set(_s["sample"]) - set(ASCII) - {" ", "\u200b"}))

# The fonts the writer draws a character in when the game's font lacks it, each family in the
# size closest to the font it stands in for (next to the main font, else fonts/): Ark Pixel
# (Latin, Greek, Cyrillic, Vietnamese, 10 and 12 px), Fusion Pixel (Chinese, Japanese, Korean
# and Latin, 8, 10 and 12 px, in the destination's forms of the characters), Noto Sans (one
# font per script, see SHAPED and OUTLINE), GNU Unifont (all of Unicode's first plane, 16 px:
# what the others lack). The families missing on disk are skipped.
FAMILIES = {
    "ark": {10: "ark-pixel-10px-proportional-latin.ttf", 12: "ark-pixel-12px-proportional-latin.ttf"},
    **{f"fusion-{v}": {n: f"fusion-pixel-{n}px-proportional-{v}.ttf" for n in (8, 10, 12)}
       for v in ("latin", "ja", "zh_hans", "zh_hant", "ko")},
    # Noto is drawn from outlines: at the game font's size or the nearest of these (10 px stays
    # legible for Devanagari), not always 16 px as a bitmap font would be.
    # 8 px for a name plate's small font: a name in it stays readable.
    **{f"noto-{name}": {n: f"{font}*-Regular.ttf" for n in (8, 10, 12, 16)} for name, (font, *_) in SHAPED.items()},
    **{f"noto-{name}": {n: f"{font}-Regular.ttf" for n in (8, 10, 12, 16)} for name, font in OUTLINE.items()},
    # Latin, Greek (polytonic too) and Cyrillic letters the pixel fonts lack, at the game's size.
    "noto-sans": {n: "NotoSans-Regular.ttf" for n in (8, 10, 12, 16)},
    "unifont": {16: "unifont-*.otf"},
    # In place of a game font lacking some of an alphabet's letters (Serbian љ, Greek accents,
    # Hungarian ő): Galmuri (github.com/quiple/galmuri, OFL) at 8, 10 and 12 px.
    "galmuri": {8: "Galmuri7.ttf", 10: "Galmuri9.ttf", 12: "Galmuri11.ttf"},
}


STAND_INS = [lambda n: (FAMILIES["galmuri"].get(n), n)]


def stand_in(size, folder, has):
    """A font of about the same pixel size to draw an alphabet in instead of a game font that
    lacks some of its letters: the first of STAND_INS that has them all (`has(path, size)`), else None."""
    for pick in STAND_INS:
        name, n = pick(size)
        path = next((d / name for d in (Path(folder), FONTS) if name and is_font(d / name)), None)
        if path and has(str(path), n):
            return str(path), n
    return None


# The repository's fonts (fonts/README.md), where a font is not next to the game font.
FONTS = Path(__file__).resolve().parents[1] / "fonts"


def is_font(path):
    """Whether the file is a font, not a Git LFS pointer left in its place (a checkout without
    git-lfs, or a `git archive` of the repository)."""
    try:
        with open(path, "rb") as f:
            return f.read(4) in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")
    except OSError:
        return False


def families(code, folder):
    """The fallback families for destination `code` ([{size: path}]), from `folder`: the
    Chinese, Japanese or Korean forms its own (Japanese for the others: names kept in kana or
    kanji), then Latin, then everything."""
    cjk = {"han_hans": "zh_hans", "han_hant": "zh_hant", "hangul": "ko"}.get(DESTINATIONS[code].get("script"), "ja")
    out = []
    script = DESTINATIONS[code].get("script")
    noto = [f"noto-{script}"] if script in SHAPED or script in OUTLINE else []
    # Not Unifont for a script that needs shaping: it would draw its letters unjoined, so
    # without the Noto font they are missing, and the home page says so.
    last = [] if script in SHAPED else ["unifont"]
    for name in [f"fusion-{cjk}", *noto, "ark", "fusion-latin", "noto-sans", *last]:
        sizes = {}
        for n, pattern in FAMILIES[name].items():
            found = [p for p in sorted(Path(folder).glob(pattern)) if is_font(p)] or \
                [p for p in sorted(FONTS.glob(pattern)) if is_font(p)]
            if found:
                sizes[n] = str(found[-1])
        if sizes:
            out.append(sizes)
    return out


GENERIC_PLAIN = "(a shorter whole word with the same meaning, not a longer one)"
GENERIC_OWN = "(a word cut short that games do not use)"


def _generic(name, script="latin", letters=""):
    """A destination without examples of its own: the prompts name the kinds of words to use,
    the writer measures its script's running text."""
    s = SCRIPTS[script]
    return dict(name=name, address="", script=script, plain=GENERIC_PLAIN,
                abbreviations=f"(the ones games in {name} use for hit points, level, attack and defence)",
                own=GENERIC_OWN, short=f"(the one games in {name} use, as \"HP\" is in English)",
                sample=s["sample"], letters=s["letters"] + letters)


DESTINATIONS["ru"]["script"], DESTINATIONS["el"]["script"] = "cyrillic", "greek"
DESTINATIONS.update({
    "zh_hans": dict(
        name="Simplified Chinese", address="", script="han_hans",
        plain='(草原 in 2 characters: "草地", not "大草原")',
        abbreviations='(HP, MP, 等级 as "Lv", 攻, 防, "铁斧" for an iron axe)',
        own='("铁" for an iron axe, "草" for a meadow)',
        short='("铁剑", "HP")', sample=SCRIPTS["han_hans"]["sample"], letters=SCRIPTS["han_hans"]["letters"]),
    "zh_hant": dict(
        name="Traditional Chinese", address="", script="han_hant",
        plain='(草原 in 2 characters: "草地", not "大草原")',
        abbreviations='(HP, MP, 等級 as "Lv", 攻, 防, "鐵斧" for an iron axe)',
        own='("鐵" for an iron axe, "草" for a meadow)',
        short='("鐵劍", "HP")', sample=SCRIPTS["han_hant"]["sample"], letters=SCRIPTS["han_hant"]["letters"]),
    "ko": dict(
        name="Korean", address="반말 or 존댓말", script="hangul",
        plain='(평지 in 2 characters: "들판", not "평원지대")',
        abbreviations='(HP, MP, Lv, 공격, 방어, "철도끼" for an iron axe)',
        own='("평원지", "철도")',
        short='("철검", "HP")', sample=SCRIPTS["hangul"]["sample"], letters=SCRIPTS["hangul"]["letters"]),
    # Latin script
    "nl": _generic("Dutch", letters="éëïóöüĳ"), "sv": _generic("Swedish", letters="åäöÅÄÖé"),
    "da": _generic("Danish", letters="æøåÆØÅé"), "nb": _generic("Norwegian", letters="æøåÆØÅéóò"),
    "fi": _generic("Finnish", letters="äöåÄÖÅšž"), "is": _generic("Icelandic", letters="áéíóúýþæöðÁÉÍÓÚÝÞÆÖÐ"),
    "pl": _generic("Polish", letters="ąćęłńóśźżĄĆĘŁŃÓŚŹŻ„”"),
    "cs": _generic("Czech", letters="áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ„“"),
    "sk": _generic("Slovak", letters="áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ„“"),
    "sl": _generic("Slovenian", letters="čšžČŠŽ„“"), "hr": _generic("Croatian", letters="čćđšžČĆĐŠŽ„“"),
    "ro": _generic("Romanian", letters="ăâîșțĂÂÎȘȚ„”"), "hu": _generic("Hungarian", letters="áéíóöőúüűÁÉÍÓÖŐÚÜŰ„”"),
    "tr": _generic("Turkish", letters="çğıöşüÇĞİÖŞÜâî"), "az": _generic("Azerbaijani", letters="çəğıöşüÇƏĞİÖŞÜ"),
    "et": _generic("Estonian", letters="äöõüšžÄÖÕÜŠŽ„“"), "lv": _generic("Latvian", letters="āčēģīķļņšūžĀČĒĢĪĶĻŅŠŪŽ"),
    "lt": _generic("Lithuanian", letters="ąčęėįšųūžĄČĘĖĮŠŲŪŽ„“"), "sq": _generic("Albanian", letters="çëÇË"),
    "ca": _generic("Catalan", letters="àçèéíïòóúüÀÇÈÉÍÏÒÓÚÜ·«»"), "eu": _generic("Basque", letters="ñÑ"),
    "gl": _generic("Galician", letters="áéíóúñüÁÉÍÓÚÑÜ"), "ga": _generic("Irish", letters="áéíóúÁÉÍÓÚ"),
    "cy": _generic("Welsh", letters="âêîôûŵŷäëïöüáéíóúàèìòù"), "mt": _generic("Maltese", letters="ċġħżàèìòùĊĠĦŻ"),
    "eo": _generic("Esperanto", letters="ĉĝĥĵŝŭĈĜĤĴŜŬ"), "af": _generic("Afrikaans", letters="êëïôûéèÊËÏÔÛÉÈ"),
    "id": _generic("Indonesian"), "ms": _generic("Malay"), "tl": _generic("Filipino", letters="ñÑ"),
    "sw": _generic("Swahili"), "vi": _generic("Vietnamese", letters=_viet()),
    "la": _generic("Classical Latin", letters="āēīōūȳĀĒĪŌŪȲ"),
    # Greek script; Ancient Greek's accents and breathings (polytonic) are drawn where a font has them
    "grc": _generic("Ancient Greek", "greek", _range(0x1F00, 0x1FFE) + "·"),
    # Cyrillic script
    "uk": _generic("Ukrainian", "cyrillic", "ґєіїҐЄІЇ’"), "be": _generic("Belarusian", "cyrillic", "ўіЎІ’"),
    "bg": _generic("Bulgarian", "cyrillic"), "sr": _generic("Serbian", "cyrillic", "ђјљњћџЂЈЉЊЋЏ"),
    "mk": _generic("Macedonian", "cyrillic", "ѓѕјљњќџЃЅЈЉЊЌЏ"),
    "kk": _generic("Kazakh", "cyrillic", "әғқңөұүһіӘҒҚҢӨҰҮҺІ"), "mn": _generic("Mongolian", "cyrillic", "өүӨҮ"),
    # Other scripts, drawn with Unifont where the game's fonts have none of their letters
    "hy": _generic("Armenian", "armenian"), "ka": _generic("Georgian", "georgian"),
    "he": _generic("Hebrew", "hebrew"), "yi": _generic("Yiddish", "hebrew", _range(0x05F0, 0x05F2)),
    "ar": _generic("Arabic", "arabic"),
    "fa": _generic("Persian", "arabic", _arabic("پچژگکی۰۱۲۳۴۵۶۷۸۹")),
    "ur": _generic("Urdu", "arabic", _arabic("ٹڈڑںھہےپچژگکی")),
    "th": _generic("Thai", "thai"), "lo": _generic("Lao", "lao"),
    # Scripts that need shaping, drawn when their Noto font is found (fonts/)
    "hi": _generic("Hindi", "devanagari"), "mr": _generic("Marathi", "devanagari"),
    "ne": _generic("Nepali", "devanagari"), "bn": _generic("Bengali", "bengali"),
    "pa": _generic("Punjabi", "gurmukhi"), "gu": _generic("Gujarati", "gujarati"), "or": _generic("Odia", "oriya"),
    "ta": _generic("Tamil", "tamil"), "te": _generic("Telugu", "telugu"), "kn": _generic("Kannada", "kannada"),
    "ml": _generic("Malayalam", "malayalam"), "si": _generic("Sinhala", "sinhala"), "km": _generic("Khmer", "khmer"),
    "my": _generic("Burmese", "myanmar"), "bo": _generic("Tibetan", "tibetan"),
})


def script_note(code):
    """The prompts' paragraph for a destination not written in Latin letters ("" for Latin)."""
    lang = DESTINATIONS[code]
    script = lang.get("script") or "latin"
    if script == "latin":
        return ""
    words = {"han_hans": "Chinese characters", "han_hant": "Chinese characters", "hangul": "Hangul"}
    return SCRIPT_NOTE.format(script=words.get(script, script.capitalize() + " letters"), name=lang["name"],
                              breaks=BREAKS.format(name=lang["name"]) if SCRIPTS[script].get("spaceless") else "")


def plain_note(code):
    """The prompts' paragraph for a destination without examples of its own ("" otherwise)."""
    lang = DESTINATIONS[code]
    return PLAIN_WORDS.format(name=lang["name"]) if lang.get("plain") == GENERIC_PLAIN else ""


def spaceless(code):
    """Whether the destination is written without spaces between words (lines break inside)."""
    script = DESTINATIONS[code].get("script") or "latin"
    return script in ("han_hans", "han_hant") or bool(SCRIPTS[script].get("spaceless"))


def rtl(code):
    return SCRIPTS[DESTINATIONS[code].get("script") or "latin"]["rtl"]
