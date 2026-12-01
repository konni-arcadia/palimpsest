# SPDX-License-Identifier: AGPL-3.0-only
"""Can Claude recover the text of a screen better than the best OCR reader alone?

Usage: python correct.py <variant> <out.jsonl> [--limit N] [--model ID] [--effort LEVEL]

Variants:
  text   the four readers' readings of every line, no image
  both   the readings and the frame
  image  the frame and the line boxes only; the model reads it itself

Runs on the checked OCR sample (data/ocr-bench/check-v2 and its answers) and scores the
character at each checked position.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from palimpsest.ask.common import ROOT, ask, client, frame_block

from palimpsest.read.compare import align, norm  # noqa: E402

CAPTURES = ROOT / "data" / "corpus" / "captures"
BENCH = ROOT / "data" / "ocr-bench"

SYSTEM = """You transcribe the Japanese text shown on a video game screen.
The screen comes from an emulator at its native resolution and uses a pixel font. Your
transcription must be exactly what is displayed, character for character: no translation,
no correction of the game's wording, no added punctuation. Keep small kana (っ, ゃ, ァ) and
dakuten/handakuten exactly as drawn. Latin letters and digits are written as half-width.
For each numbered line you are given, give the text of that line as displayed."""

SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object",
        "properties": {"index": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["index", "text"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False,
}


def readings_by_capture():
    return {r["capture"]: r for r in map(json.loads, open(BENCH / "readings.jsonl", encoding="utf-8"))}


def line_texts(rec):
    """For each MeikiOCR line: its box and every reader's text for it."""
    from palimpsest.read.compare import text_for
    R = rec["readers"]
    manga = {tuple(l["box"]): l["text"] for l in R["manga"]["lines"]}
    out = []
    for i, line in enumerate(R["meiki"]["lines"]):
        out.append({"index": i, "box": line["box"], "meiki": norm(line["text"]),
                    "vision": text_for(line["box"], R["vision"]["lines"]) or "",
                    "paddle": text_for(line["box"], R["paddle"]["lines"]) or "",
                    "manga": norm(manga.get(tuple(line["box"]), ""))})
    return out


def prompt(variant, capture, lines):
    content = []
    if variant in ("both", "image"):
        content.append(frame_block(CAPTURES / capture))
    rows = []
    for l in lines:
        x, y, w, h = l["box"]
        row = f"Line {l['index']}: box x={x} y={y} w={w} h={h} (native pixels)"
        if variant != "image":
            row += "".join(f"\n  {k}: {l[k] or '(nothing)'}" for k in ("meiki", "paddle", "manga", "vision"))
        rows.append(row)
    intro = {"text": "Four OCR engines read this screen. They make different mistakes; reconstruct what "
                     "is actually displayed on each line.",
             "both": "Here is the screen, and what four OCR engines read on each line. They make "
                     "different mistakes; check against the image and give what is actually displayed.",
             "image": "Here is the screen. Read the text on each of these lines."}[variant]
    content.append({"type": "text", "text": intro + "\n\n" + "\n".join(rows)})
    return content


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=["text", "both", "image"])
    p.add_argument("out")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model")
    p.add_argument("--effort", default="low")
    a = p.parse_args()

    readings = readings_by_capture()
    items = []
    for f in sorted((BENCH / "check-v2" / "sample").glob("i*.json")):
        d = json.load(open(f, encoding="utf-8"))
        ans = json.load(open(BENCH / "answers" / "answers" / f.name, encoding="utf-8"))
        c, note = ans.get("choice"), (ans.get("note") or "").strip()
        if c == "__none__" and len(note) == 1:
            c = note
        if c in (None, "__unsure__"):
            continue
        items.append((f.stem, d, c))
    if a.limit:
        items = items[: a.limit]

    cl = client()

    def run(item):
        iid, d, truth = item
        lines = line_texts(readings[d["capture"]])
        result, stats = ask(cl, SYSTEM, prompt(a.variant, d["capture"], lines), SCHEMA,
                            effort=a.effort, model=a.model)
        got = None
        if result:
            text = next((norm(l["text"]) for l in result["lines"] if l["index"] == d["line"]), "")
            anchor = lines[d["line"]]["meiki"]
            got = align(anchor, text)[d["pos"]] if d["pos"] < len(anchor) else None
        if truth == "__notchar__":
            ok = not got
        elif truth == "__none__":
            ok = False  # the right character is unknown; nothing can be scored right
        else:
            ok = got == truth
        return {"id": iid, "variant": a.variant, "majority": d["majority"], "truth": truth, "got": got,
                "ok": ok, **stats}

    with ThreadPoolExecutor(8) as pool, open(a.out, "w", encoding="utf-8") as f:
        for r in pool.map(run, items):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
