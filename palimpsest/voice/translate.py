# SPDX-License-Identifier: AGPL-3.0-only
"""Translate a cutscene's spoken lines into subtitles, with the game's names.

    python translate.py <asr.json> <out.json> --model anime --target fr --glossary <glossary.json>
                        [--title 風の伝説ザナドゥII --system "PC Engine CD"] [--backend claude-code]

The lines come from speech recognition (asr.py): names are often misheard (アリオス as 有吉,
イシュタリア as イスタリア), so the call is given the whole glossary of the game's names with
their readings, not only the terms seen in the text, and asked for the line as the game would
write it before translating it. The lines before it are given too, as the screen pipeline gives
its history, so the speaker and the address hold from one line to the next.

The glossary is the one the screen pipeline keeps (glossary.<target> of a seed's game.json,
names.py); when --glossary does not exist yet, it is made by names.research (one call with the
web), as a game's onboarding does. Every call goes through the configured backend
(common.client: the API, or the Claude subscription with --backend claude-code).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from palimpsest import names  # noqa: E402
from palimpsest.ask.common import ask, client  # noqa: E402
from palimpsest.languages import DESTINATIONS  # noqa: E402

HISTORY = 8  # lines before this one given with it
MODEL = "claude-opus-5-5"

SYSTEM = """You write the {language} subtitles of a Japanese video game's voiced cutscene, one \
spoken line at a time. Each line is a speech recogniser's transcript: it may mishear the game's \
names (a name heard as a common word or another name with similar sounds), drop or swap a \
syllable, and mishear shouts and sound effects. The game's names are listed with how they are \
written in {language}, and the text the game showed on screen with its translation, as written \
there. First restore the line as the game's script would write it, changing only what the sounds \
allow, and towards a name or term only when it is in the names list or in the screen's text \
(written as the screen writes it, not another spelling); a katakana word heard whole \
is kept as heard unless a listed name sounds the same (not merely alike), and a name in neither \
list is never turned into another word. Then translate it as a \
subtitle: natural spoken {language}, faithful to tone and register, short enough to read while \
it is said (about {chars} characters per second of speech at most), names exactly as listed. \
speaker: who says it, from the context, or "" when unsure. noise: true when the transcript is \
not speech (a cry, an effect, music heard as words); the translation is then ""."""

SCHEMA = {"type": "object", "properties": {
    "japanese": {"type": "string"}, "translation": {"type": "string"}, "speaker": {"type": "string"},
    "noise": {"type": "boolean"}},
    "required": ["japanese", "translation", "speaker", "noise"], "additionalProperties": False}


def names_list(glossary):
    rows = [f"- {t} → {e['translation']}" + (f" ({e['kind']})" if e.get("kind") else "")
            for t, e in glossary.items() if e.get("translation")]
    return "Names of this game:\n" + "\n".join(rows) if rows else ""


def screen_list(screen):
    rows = [f"- {j} → {t}" for j, t in screen if j and t]
    return "Text this game showed on screen (Japanese → as translated there):\n" + "\n".join(rows) if rows else ""


def request(text, seconds, history, glossary, screen=()):
    parts = []
    if glossary:
        parts.append({"type": "text", "text": names_list(glossary), "cache_control": {"type": "ephemeral"}})
    if screen:
        parts.append({"type": "text", "text": screen_list(screen)})
    if history:
        parts.append({"type": "text", "text": "Lines before this one (restored Japanese → subtitle):\n"
                      + "\n".join(f"- {h['speaker'] + ': ' if h.get('speaker') else ''}{h['japanese']} → "
                                  f"{h['translation']}" for h in history)})
    parts.append({"type": "text", "text": f"Transcript of this line ({seconds:.1f} s of speech): {text}"})
    return parts


def get_glossary(path, c, title, system, target):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ident = {"title": title, "system": system}
    entries, stats = names.research(c, ident, target)
    glossary = {}
    names.apply(glossary, entries)
    path.write_text(json.dumps(glossary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"names: {len(glossary)} entries, {stats.get('seconds', 0):.1f} s, {stats.get('web_searches')} searches")
    return glossary


def translate_line(c, text, seconds, history, glossary, target, chars=17, screen=()):
    system = SYSTEM.format(language=DESTINATIONS[target]["name"], chars=chars)
    return ask(c, system, request(text, seconds, history, glossary, screen), SCHEMA, effort="low", max_tokens=2000,
               model=MODEL)


MANY = {"type": "object", "properties": {"lines": {"type": "array", "items": SCHEMA}},
        "required": ["lines"], "additionalProperties": False}


def translate_lines(c, heard, history, glossary, target, chars=17, screen=()):
    """Several lines said one after the other, in one call (live: those that came while the call
    before was answered). heard: [(transcript, seconds)]. Returns ([answer per line] or None, stats)."""
    if len(heard) == 1:
        got, stats = translate_line(c, heard[0][0], heard[0][1], history, glossary, target, chars, screen)
        return ([got] if got else None), stats
    system = SYSTEM.format(language=DESTINATIONS[target]["name"], chars=chars) + \
        f" Several lines come at once, in the order they were said: answer each, in that order ({len(heard)} lines)."
    parts = request("", 0, history, glossary, screen)[:-1]
    parts.append({"type": "text", "text": "Transcripts of these lines, in order:\n" + "\n".join(
        f"{i + 1}. ({sec:.1f} s of speech) {text}" for i, (text, sec) in enumerate(heard))})
    got, stats = ask(c, system, parts, MANY, effort="low", max_tokens=4000, model=MODEL)
    lines = (got or {}).get("lines")
    if not lines or len(lines) != len(heard):
        return None, stats | {"error": stats.get("error") or f"{len(lines or [])} answers for {len(heard)} lines"}
    return lines, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asr")
    ap.add_argument("out")
    ap.add_argument("--model", default="anime")
    ap.add_argument("--target", default="fr")
    ap.add_argument("--glossary", required=True)
    ap.add_argument("--title", default="風の伝説ザナドゥII")
    ap.add_argument("--system", default="PC Engine CD-ROM²")
    ap.add_argument("--backend", default="claude-code")
    args = ap.parse_args()
    c = client(args.backend)
    glossary = get_glossary(args.glossary, c, args.title, args.system, args.target)
    d = json.load(open(args.asr, encoding="utf-8"))
    out, history = [], []
    for (a, b), heard in zip(d["lines"], d["models"][args.model]["lines"]):
        if not re.search(r"[^\W_]", heard["text"]):  # a cry heard as punctuation alone: no call
            out.append({"start": a, "end": b, "heard": heard["text"], "japanese": "", "translation": "",
                        "speaker": "", "noise": True, "seconds": 0})
            continue
        t = time.time()
        got, stats = translate_line(c, heard["text"], b - a, history, glossary, args.target)
        got = got or {"japanese": "", "translation": "", "speaker": "", "noise": True, "error": stats.get("error")}
        line = {"start": a, "end": b, "heard": heard["text"], **got, "seconds": round(time.time() - t, 2)}
        out.append(line)
        if not got.get("noise"):
            history = (history + [line])[-HISTORY:]
        print(f"{a:6.1f} {line['seconds']:4.1f}s {heard['text']} → {got.get('japanese')} → {got.get('translation')}",
              flush=True)
        json.dump({"target": args.target, "model": args.model, "lines": out}, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    if hasattr(c, "close"):
        c.close()


if __name__ == "__main__":
    main()
