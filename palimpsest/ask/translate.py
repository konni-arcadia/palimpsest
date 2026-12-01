# SPDX-License-Identifier: AGPL-3.0-only
"""Translate play sequences screen by screen, with and without the session's history.

Usage: python translate.py <out dir> [--games N] [--screens N] [--target fr]

For each game, the first screens with text (in play order) are translated twice:
  isolated  each screen on its own
  context   with the previous screens' text and translations, as a play session would have
Each screen gets the frame and the four OCR readings, and a length limit per text block so the
translation can be drawn in the space of the original.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from palimpsest.ask.common import ask, client, frame_block
from palimpsest.ask.correct import CAPTURES, line_texts, readings_by_capture

LANGUAGES = {"fr": "French", "en": "English"}
HISTORY = 12  # previous screens given in context

SYSTEM = """You translate Japanese video game screens for a player, in place: each translation
will be drawn where the Japanese text was, in a small pixel font, so it must fit the space given.

You get the screen, what four OCR engines read on each line (they make different mistakes; the
image is the reference), and the lines grouped into text blocks with a size limit for each.
For each block: give the Japanese as displayed, who speaks if the screen shows it, and a
translation into {language} that reads naturally for a game of that era and fits the limit
(at most the given number of lines, each at most the given number of characters). Shorten or
rephrase to fit; never cut a sentence off. Menu items and labels stay short. Keep names
consistent with earlier screens when they are given.

Translate only what the screen says. Never add a name, a fact or anything else from what you
know of the game, even when you recognise it: a person the text leaves unnamed stays unnamed,
and what the text keeps vague stays vague. Every name in a translation is one written on this
screen or on the earlier screens given."""

SCHEMA = {
    "type": "object",
    "properties": {"blocks": {"type": "array", "items": {
        "type": "object",
        "properties": {"block": {"type": "integer"}, "japanese": {"type": "string"},
                       "speaker": {"type": "string"},
                       "translation_lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["block", "japanese", "speaker", "translation_lines"],
        "additionalProperties": False}}},
    "required": ["blocks"], "additionalProperties": False,
}

GLYPH_W, LATIN_W = 8, 6  # assumed Latin pixel font: 6 px per character, two rows per Japanese row
TALLER = 2.5  # a line this many times taller (or shorter) than the block's is not of it: a logo over a menu
SPECK = 6     # pixels: a line this short (a cursor's dot, an ellipsis read alone) stays with its block


def blocks(lines):
    """Group OCR lines into blocks: consecutive lines that are close vertically and overlap
    horizontally, of about the same height (a title's big drawn letters are not one block with
    the menu under them). Each block gets a limit of rows and columns for an 8-pixel Latin font."""
    out = []
    for l in sorted(lines, key=lambda l: (l["box"][1], l["box"][0])):
        x, y, w, h = l["box"]
        # The block just above, not only the last one: two columns side by side (a menu next
        # to a list) interleave when the lines are taken top to bottom.
        b = next((b for b in reversed(out)
                  if y - b["y1"] < h and min(x + w, b["x1"]) > max(x, b["x0"])
                  and (min(h, b["h"]) < SPECK or max(h, b["h"]) <= TALLER * min(h, b["h"]))), None)
        if b:
            b["lines"].append(l["index"])
            b["x0"], b["x1"], b["y1"] = min(b["x0"], x), max(b["x1"], x + w), y + h
        else:
            out.append({"lines": [l["index"]], "x0": x, "x1": x + w, "y0": y, "y1": y + h, "h": h})
    for i, b in enumerate(out):
        del b["h"]
        b["block"] = i
        b["max_lines"] = 2 * len(b["lines"])
        b["max_chars"] = max(4, (b["x1"] - b["x0"]) // LATIN_W)
    return out


def content(capture, lines, groups, history):
    parts = []
    if history:
        past = "\n".join(f"- {h['japanese']} → {h['translation']}" for h in history)
        parts.append({"type": "text", "text": "Earlier screens in this session (Japanese → translation):\n" + past})
    parts.append(frame_block(CAPTURES / capture))
    rows = [f"Line {l['index']}: " + " | ".join(f"{k}: {l[k] or '-'}" for k in ("meiki", "paddle", "manga", "vision"))
            for l in lines]
    blk = [f"Block {b['block']}: lines {b['lines']}, at most {b['max_lines']} lines of {b['max_chars']} characters"
           for b in groups]
    parts.append({"type": "text", "text": "OCR readings:\n" + "\n".join(rows) + "\n\nText blocks:\n" + "\n".join(blk)})
    return parts


def fits(groups, result):
    limits = {b["block"]: b for b in groups}
    for r in result["blocks"]:
        b = limits.get(r["block"])
        if b and (len(r["translation_lines"]) > b["max_lines"]
                  or any(len(t) > b["max_chars"] for t in r["translation_lines"])):
            return False
    return True


def run_game(cl, game, screens, language, out, variants, model, effort):
    """game is a capture folder, optionally with @<first frame> to skip title and setup screens."""
    game_dir, _, start = game.partition("@")
    readings = readings_by_capture()
    caps = [json.loads(l) for l in open(CAPTURES / game_dir / "captures.jsonl", encoding="utf-8")]
    caps = [c for c in caps if c["has_text"] and c["frame"] >= int(start or 0)][:screens]
    system = SYSTEM.format(language=language)
    history, records = [], []
    for c in caps:
        key = f"{game_dir}/{c['file']}"
        lines = [l for l in line_texts(readings[key]) if l["meiki"] or l["paddle"] or l["manga"]]
        if not lines:
            continue
        groups = blocks(lines)
        rec = {"capture": key, "game": c["game"], "blocks": groups}
        for variant, hist in (("isolated", []), ("context", history[-HISTORY:])):
            if variant not in variants:
                continue
            result, stats = ask(cl, system, content(key, lines, groups, hist), SCHEMA, effort=effort, model=model)
            rec[variant] = {"result": result, "fits": bool(result) and fits(groups, result), **stats}
        ctx = rec.get("context", {}).get("result")
        if ctx:
            for b in ctx["blocks"]:
                history.append({"japanese": b["japanese"], "translation": " ".join(b["translation_lines"])})
        records.append(rec)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return game_dir, len(records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--games", nargs="+", required=True, help="capture folders, optionally <folder>@<first frame>")
    p.add_argument("--screens", type=int, default=12)
    p.add_argument("--target", default="fr", choices=sorted(LANGUAGES))
    p.add_argument("--variants", nargs="+", default=["isolated", "context"], choices=["isolated", "context"])
    p.add_argument("--model")
    p.add_argument("--effort", default="medium")
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cl = client()
    with ThreadPoolExecutor(len(a.games)) as pool:
        for game, n in pool.map(lambda g: run_game(cl, g, a.screens, LANGUAGES[a.target], out,
                                                       a.variants, a.model, a.effort), a.games):
            print(f"{game}: {n} screens", flush=True)


if __name__ == "__main__":
    main()
