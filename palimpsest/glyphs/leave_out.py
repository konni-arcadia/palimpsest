# SPDX-License-Identifier: AGPL-3.0-only
"""Read the annotated corpus with glyph tables, one screen left out at a time.

Usage: python leave_out.py <corpus dir> <local.jsonl> [--json out.json] [--threshold 0.1]
       python leave_out.py - - --from-json out.json [--threshold T]

Per system, for each game, for each screen with Japanese blocks to translate: how cells are cut
(a fixed grid and its pitch, or cuts at blank columns and the widest glyph) and the table are
learnt from the game's other screens only (from the system's other screens when the game has
none), then the left-out screen's blocks are read inside their reference boxes at native
resolution. Two tables are tried: the game's (its other screens) and the system's (every other
screen of the system, other games included); "combined" takes the game's label when it knows
the glyph, else the system's.

Labels come from the reference text: a block whose cells, line by line, are as many as the
line's characters gives one label per cell; otherwise its lines are aligned as one run if the
totals agree. A second pass reads the remaining training blocks with that table and labels the
cells of runs where the reading and the reference agree or differ with the same length.

Scores are those of the baseline's scorer (same reference, same normalisation, same
blocks), next to MeikiOCR's reading of the same blocks from `local.jsonl`. An unknown cell (no
fingerprint within the threshold) is an error; "unknowns resolved" counts it as right, as if a
model read just that glyph.
"""

import argparse
import json
import multiprocessing
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
from palimpsest.glyphs.score import JAPANESE, edits, inside, norm, reading_order, xyxy  # noqa: E402

from palimpsest.glyphs.glyphs import Table, binarise, cells, scan, strip_frames  # noqa: E402

BATCHES = ["pilot", "batch1", "batch2", "batch3"]
GROW, GROW_THRESHOLD = True, 0.1      # second labelling pass, and its threshold
# Fitting the grid again per word ("words" in glyphs.cells) was tried and read worse overall.
CONFIGS = [("grid", p) for p in range(5, 33)] + [("gaps", w) for w in range(6, 33)]
UNKNOWN = "\ufffd"
MARKS = {"\u3099": "\u309b", "\u309a": "\u309c"}
MARK_CODES = {v: k for k, v in MARKS.items()}
THRESHOLDS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
PAD = 2
GROW_PX = 0
POLARITIES = (1, -1)      # (1, -1, 0) adds the background-family mask


def wild_edits(ref, got):
    """Edit distance where an unknown cell matches any one reference character."""
    prev = list(range(len(got) + 1))
    for i, cr in enumerate(ref, 1):
        cur = [i]
        for j, cg in enumerate(got, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cg != cr and cg != UNKNOWN)))
        prev = cur
    return prev[-1]


def units(text, detached):
    """Labels of a line, one per cell. With detached dakuten, a voiced kana is its base cell
    plus a mark in the row above."""
    if not detached:
        return [(c, None) for c in text]
    out = []
    for c in text:
        d = unicodedata.normalize("NFD", c)
        if len(d) == 2 and d[1] in MARKS:
            out.append((d[0], MARKS[d[1]]))
        elif d in MARKS.values() and out:
            out[-1] = (out[-1][0], d)
        else:
            out.append((c, None))
    return out


def block_lines(block_text):
    return [t for t in (norm(l) for l in block_text.split("\n")) if t]


def align(lines, ref_lines):
    """(cell, label, mark) triples when the cells and the reference agree in number."""
    detached = any(l["dakuten_row"] for l in lines)
    want = [units(t, detached) for t in ref_lines]
    have = [l["cells"] for l in lines]
    pairs = []
    if len(want) == len(have) and all(len(w) == len(h) for w, h in zip(want, have)):
        for w, h in zip(want, have):
            pairs += list(zip(h, w))
    else:
        fw = [u for w in want for u in w]
        fh = [c for h in have for c in h]
        if len(fw) == len(fh):
            pairs = list(zip(fh, fw))
    return [(c, u[0], u[1]) for c, u in pairs]


def crop(im, box):
    x, y, w, h = box
    x0, y0 = max(0, int(x) - PAD), max(0, int(y) - PAD)
    x1, y1 = min(im.shape[1], int(np.ceil(x + w)) + PAD), min(im.shape[0], int(np.ceil(y + h)) + PAD)
    return im[y0:y1, x0:x1]


def grown_mask(im, box, polarity):
    """Ink mask of a block, its box widened side by side while ink touches that side (boxes
    drawn by eye often clip the last glyph or the bottom line), by GROW_PX at most. Returns the
    mask and its top left corner in the frame."""
    x, y, w, h = box
    x0, y0 = max(0, int(x) - PAD), max(0, int(y) - PAD)
    x1, y1 = min(im.shape[1], int(np.ceil(x + w)) + PAD), min(im.shape[0], int(np.ceil(y + h)) + PAD)
    lim = (max(0, x0 - GROW_PX), max(0, y0 - GROW_PX), min(im.shape[1], x1 + GROW_PX), min(im.shape[0], y1 + GROW_PX))
    if x1 <= x0 or y1 <= y0:
        return None, None
    m = strip_frames(binarise(im[y0:y1, x0:x1], polarity))
    for _ in range(GROW_PX):
        grow = [m[:, 0].any() and x0 > lim[0], m[0].any() and y0 > lim[1],
                m[:, -1].any() and x1 < lim[2], m[-1].any() and y1 < lim[3]]
        if not any(grow):
            break
        x0, y0, x1, y1 = x0 - grow[0], y0 - grow[1], x1 + grow[2], y1 + grow[3]
        m = strip_frames(binarise(im[y0:y1, x0:x1], polarity))
    return m, (x0, y0)


def masks(screen):
    im = np.asarray(Image.open(screen["src"]).convert("RGB")).astype(np.float32)
    for b in screen["blocks"]:
        got = {p: grown_mask(im, b["box"], p) for p in POLARITIES}
        b["masks"] = {p: m for p, (m, _) in got.items() if m is not None}
        b["origin"] = {p: o for p, (m, o) in got.items() if m is not None}


def labels(block, cfg):
    """Best polarity's aligned cells for one block with one way of cutting cells."""
    best, at = [], None
    ref_lines = block_lines(block["text"])
    for p, m in block["masks"].items():
        got = align(cells(m, cfg[1], cfg[0]), ref_lines)
        if len(got) > len(best):
            best, at = got, block.get("origin", {}).get(p)
    for cell, _, _ in best:
        # Where the cell is in the frame, to show it to someone who labels glyphs.
        cell["frame_box"] = None if at is None else (at[0] + cell["x"], at[1] + cell["top"],
                                                     at[0] + cell["x1"], at[1] + cell["bottom"])
    return best


def labels_any(block, cfgs):
    """Aligned cells with the first way of cutting, among a game's best few, that aligns
    (a game may draw dialogue and menus in two fonts)."""
    for cfg in cfgs:
        got = labels(block, cfg)
        if got:
            return got
    return []


def read_any(block, cfgs, table, threshold=0.1):
    """The block read with the way of cutting, among a game's best few, that leaves the fewest
    cells unknown (then the lowest mean distance). threshold is the one cells are read at."""
    best = None
    for cfg in cfgs:
        got = read(block, cfg, table)
        unknown = sum(c[0] is None or c[1] > threshold for c in got) / max(1, len(got))
        score = (unknown, np.mean([c[1] for c in got]) if got else 1.0, -len(got))
        if got and (best is None or score < best[0]):
            best = (score, got)
    return best[1] if best else []


def entries(screen, cfg, cache):
    """(mask, label) pairs a screen gives with one way of cutting cells (marks included)."""
    key = (screen["screen"], cfg)
    if key not in cache:
        out = []
        for b in screen["blocks"]:
            for cell, label, mark in labels(b, cfg):
                out.append((cell["mask"], label))
                if mark and cell["dmask"] is not None:
                    out.append((cell["dmask"], mark))
        cache[key] = out
    return cache[key]


def build(screens, cfg, cache):
    t = Table()
    for s in screens:
        for m, label in entries(s, cfg, cache):
            t.add(m, label)
    return t


def read(block, cfg, table):
    """Per cell of a block, the nearest label and its distance, the dakuten mark's, and (for
    the diagnosis only) the reference character when the cells align with the reference text
    and whether the table holds that character, with the polarity whose cells match best."""
    best = None
    chars = table.chars()
    for p, m in block["masks"].items():
        out = []
        lines = cells(m, cfg[1], cfg[0])
        truth = {id(c): label for c, label, mark in align(lines, block_lines(block["text"]))}
        for line in lines:
            for c in line["cells"]:
                label, d = table.match(c["mask"])
                mark = table.match(c["dmask"]) if c["dmask"] is not None else (None, 1.0)
                t = truth.get(id(c))
                out.append([label, round(d, 3), mark[0], round(mark[1], 3), t, t in chars if t else None])
        score = (np.mean([c[1] for c in out]) if out else 1.0, -len(out))
        if best is None or score < best[0]:
            best = (score, out)
    return best[1] if best else []


def grow(screens, cfg, table, threshold):
    """More labels from blocks whose cells did not align with their text: read them with the
    table, align the reading with the reference, and label the cells of runs that agree or
    that differ with the same length (a glyph the table did not know, or knew wrongly)."""
    out = []
    for s in screens:
        for b in s["blocks"]:
            ref_lines = block_lines(b["text"])
            if not b["masks"] or any(align(cells(m, cfg[1], cfg[0]), ref_lines) for m in b["masks"].values()):
                continue
            best = None
            for m in b["masks"].values():
                lines = cells(m, cfg[1], cfg[0])
                if any(l["dakuten_row"] for l in lines):
                    continue
                flat = [c for l in lines for c in l["cells"]]
                got = [table.match(c["mask"]) for c in flat]
                score = np.mean([d for _, d in got]) if got else 1.0
                if flat and (best is None or score < best[0]):
                    best = (score, flat, got)
            if not best:
                continue
            _, flat, got = best
            reading = "".join(l if l is not None and d <= threshold else UNKNOWN for l, d in got)
            ref = "".join(ref_lines)
            for op, i1, i2, j1, j2 in SequenceMatcher(None, reading, ref, autojunk=False).get_opcodes():
                if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                    out += [(flat[i]["mask"], ref[j]) for i, j in zip(range(i1, i2), range(j1, j2))]
    return out


def scan_block(block, table):
    """The block read by looking for known glyphs everywhere, with the polarity that finds most."""
    best = ("", -1, 0)
    for m in block["masks"].values():
        got = scan(m, table, UNKNOWN)
        if (got[1], -got[2]) > (best[1], -best[2]):
            best = got
    return best[0]


def text_at(read_cells, threshold):
    """The block's text when fingerprints within `threshold` are accepted."""
    out = []
    for label, d, mark, md, *_ in read_cells:
        if label is None or d > threshold:
            out.append(UNKNOWN)
            continue
        if mark in MARK_CODES and md <= threshold:
            label = unicodedata.normalize("NFC", label + MARK_CODES[mark])
        out.append(label)
    return "".join(out)


def combined(game_cells, system_cells, threshold):
    """Per cell, the game table's label when it knows the glyph, else the system table's."""
    return [g if g[0] is not None and g[1] <= threshold else s for g, s in zip(game_cells, system_cells)]


def run_system(args):
    """Leave-one-screen-out over one system's games, with the game's table and the system's."""
    system, games = args
    for screens in games.values():
        for s in screens:
            masks(s)
    allscreens = [s for screens in games.values() for s in screens]
    counts = {s["screen"]: Counter({cfg: sum(len(labels(b, cfg)) for b in s["blocks"]) for cfg in CONFIGS})
              for s in allscreens}
    system_tally = Counter()
    for c in counts.values():
        system_tally.update(c)
    cache, tables = {}, {}

    def table(kind, cfg, screens):
        if (kind, cfg) not in tables:
            tables[(kind, cfg)] = build(screens, cfg, cache)
        return tables[(kind, cfg)]

    results, fonts = [], []
    for game, screens in games.items():
        game_tally = Counter()
        for s in screens:
            game_tally.update(counts[s["screen"]])
        for s in screens:
            if not any(b["test"] for b in s["blocks"]):
                continue
            own = counts[s["screen"]]
            train = Counter({c: game_tally[c] - own[c] for c in CONFIGS})
            if max(train.values()) > 0:
                cfg, source = max(CONFIGS, key=lambda c: (train[c], c[0] == "grid", -c[1])), "game"
            else:
                rest = Counter({c: system_tally[c] - own[c] for c in CONFIGS})
                cfg, source = max(CONFIGS, key=lambda c: (rest[c], c[0] == "grid", -c[1])), "system"
            gt = table(("game", game), cfg, screens)
            st = table("system", cfg, allscreens)
            mine = entries(s, cfg, cache)
            for m, label in mine:
                gt.add(m, label, -1)
                st.add(m, label, -1)
            extra = grow([o for o in screens if o is not s], cfg, gt, GROW_THRESHOLD) if GROW else []
            for m, label in extra:
                gt.add(m, label)
            t0 = time.perf_counter()
            blocks = []
            for b in s["blocks"]:
                if b["test"]:
                    blocks.append({"box": b["box"], "ref": norm(b["text"]), "game": read(b, cfg, gt)})
            secs = time.perf_counter() - t0
            t0 = time.perf_counter()
            for blk, b in zip(blocks, [b for b in s["blocks"] if b["test"]]):
                blk["scan"] = scan_block(b, gt)
            scan_secs = time.perf_counter() - t0
            for blk, b in zip(blocks, [b for b in s["blocks"] if b["test"]]):
                blk["system"] = read(b, cfg, st)
                blk["in_game"] = sum(c in gt.chars() for c in blk["ref"])
                blk["in_system"] = sum(c in st.chars() for c in blk["ref"])
            n_game, n_system = len(gt), len(st)
            for m, label in mine:
                gt.add(m, label)
                st.add(m, label)
            for m, label in extra:
                gt.add(m, label, -1)
            lab = sum(len(labels(b, cfg)) for b in s["blocks"] if b["test"])
            chars = sum(len(norm(b["text"])) for b in s["blocks"] if b["test"])
            results.append({"screen": s["screen"], "system": system, "game": game, "cfg": list(cfg),
                            "cfg_from": source, "game_shapes": n_game, "system_shapes": n_system,
                            "train_screens": len(screens) - 1, "seconds": secs, "scan_seconds": scan_secs, "blocks": blocks,
                            "own_fit": lab / chars if chars else 0})
        cfg = max(CONFIGS, key=lambda c: (game_tally[c], c[0] == "grid", -c[1]))
        full = table(("game", game), cfg, screens) if game_tally[cfg] else Table()
        fonts.append({"system": system, "game": game, "cfg": list(cfg), "shapes": len(full),
                      "chars": len(full.chars()), "screens": len(screens),
                      "labelled": game_tally[cfg],
                      "chars_total": sum(len(norm(b["text"])) for s in screens for b in s["blocks"]),
                      "ambiguous": [sorted(ls, key=ls.get, reverse=True)[:2] for ls in full.labels if len(ls) > 1]})
    return {"system": system, "results": results, "fonts": fonts}


def meiki_text(run, box):
    rb = xyxy(box)
    return norm("".join(l["text"] for l in reading_order(inside(run["raw"]["meiki"], rb))))


VARIANTS = ("game", "system", "combined", "scan")


def block_cells(b, variant, threshold):
    if variant == "combined":
        return combined(b["game"], b["system"], threshold)
    return b[variant]


def tally(results, variant, threshold):
    c = Counter()
    for r in results:
        for b in r["blocks"]:
            if variant == "scan":
                got = b["scan"]
                cs = got
            else:
                cs = block_cells(b, variant, threshold)
                got = text_at(cs, threshold)
            c["screens_seen"] += 0
            c["blocks"] += 1
            c["chars"] += len(b["ref"])
            c["table"] += edits(b["ref"], got)
            c["resolved"] += wild_edits(b["ref"], got)
            c["meiki"] += edits(b["ref"], b["meiki"])
            # The table's text when it knows every cell of the block, else MeikiOCR's.
            whole = bool(got) and UNKNOWN not in got
            c["hybrid"] += edits(b["ref"], got if whole else b["meiki"])
            c["whole"] += whole
            c["whole_chars"] += len(b["ref"]) if whole else 0
            c["whole_errors"] += edits(b["ref"], got) if whole else 0
            c["exact"] += got == b["ref"]
            c["exact_resolved"] += wild_edits(b["ref"], got) == 0
            c["meiki_exact"] += b["meiki"] == b["ref"]
            c["cells"] += len(cs)
            c["unknown"] += got.count(UNKNOWN)
    return c


def pc(x, y):
    return f"{100 * x / y:.0f}%" if y else "-"


HEAD = ("| | screens | blocks | chars | MeikiOCR | glyph table | unknowns resolved | cells unknown | "
        "exact (Meiki / table / resolved) | blocks fully known (their error) | table if fully known, "
        "else MeikiOCR |\n|---|---|---|---|---|---|---|---|---|---|---|")


def row(name, results, variant, threshold):
    c = tally(results, variant, threshold)
    if not c["chars"]:
        return f"| {name} | {len(results)} | 0 | | | | | | | | |"
    return (f"| {name} | {len(results)} | {c['blocks']} | {c['chars']} | {pc(c['meiki'], c['chars'])} | "
            f"{pc(c['table'], c['chars'])} | {pc(c['resolved'], c['chars'])} | {pc(c['unknown'], c['cells'])} | "
            f"{pc(c['meiki_exact'], c['blocks'])} / {pc(c['exact'], c['blocks'])} / "
            f"{pc(c['exact_resolved'], c['blocks'])} | {pc(c['whole'], c['blocks'])} "
            f"({pc(c['whole_errors'], c['whole_chars'])}) | {pc(c['hybrid'], c['chars'])} |")


def report(out, threshold):
    results = [r for g in out for r in g["results"]]
    fonts = [f for g in out for f in g["fonts"]]
    print(f"Threshold {threshold}: a cell takes the nearest fingerprint's label when at most "
          f"{100 * threshold:.0f}% of its pixels differ.\n")
    print("## All screens, by table\n")
    print(HEAD)
    for v in VARIANTS:
        print(row(v, results, v, threshold))
    print("\n## Threshold (combined table)\n")
    print(HEAD.replace("| | screens", "| threshold | screens"))
    for t in THRESHOLDS:
        print(row(f"{t}", results, "combined", t))
    print("\n## By number of other screens of the game (game table)\n")
    print(HEAD)
    for lo, hi in ((0, 0), (1, 2), (3, 6), (7, 999)):
        rs = [r for r in results if lo <= r["train_screens"] <= hi]
        print(row(f"{lo}-{hi}" if hi < 999 else f"{lo}+", rs, "game", threshold))
        print(row(f"{lo}-{hi}" if hi < 999 else f"{lo}+" + " (scan)", rs, "scan", threshold))
    for v in ("game", "combined", "scan"):
        print(f"\n## By system ({v})\n")
        print(HEAD)
        for sy in sorted({r["system"] for r in results}):
            print(row(sy, [r for r in results if r["system"] == sy], v, threshold))
    print("\n## How cells are cut, by system (games with labels)\n")
    print("| system | games | grid | gaps | none | median labelled share |\n|---|---|---|---|---|---|")
    for sy in sorted({f["system"] for f in fonts}):
        fs = [f for f in fonts if f["system"] == sy]
        kinds = Counter(f["cfg"][0] if f["labelled"] else "none" for f in fs)
        shares = sorted(f["labelled"] / f["chars_total"] for f in fs if f["chars_total"])
        print(f"| {sy} | {len(fs)} | {kinds['grid']} | {kinds['gaps']} | {kinds['none']} | "
              f"{pc(shares[len(shares) // 2], 1) if shares else '-'} |")
    print("\n## Games with 4 or more test screens (game table)\n")
    print(HEAD.replace("| | screens", "| game | screens"))
    by_game = defaultdict(list)
    for r in results:
        by_game[(r["system"], r["game"])].append(r)
    cfg = {(f["system"], f["game"]): f for f in fonts}
    for k in sorted(by_game):
        if len(by_game[k]) >= 4:
            f = cfg[k]
            print(row(f"{k[0]} {k[1]} ({f['cfg'][0]} {f['cfg'][1]}, {f['shapes']} shapes)", by_game[k], "game", threshold))
    print("\n## Ambiguous shapes: one fingerprint given two labels (games where it happens)\n")
    amb = Counter()
    for f in fonts:
        for pair in {tuple(sorted(p)) for p in f["ambiguous"]}:
            amb[pair] += 1
    print(", ".join(f"{x}/{y} {n}" for (x, y), n in amb.most_common(50)))
    print("\n## Confusions (reference → read), combined table\n")
    conf = Counter()
    for r in results:
        for b in r["blocks"]:
            got = text_at(block_cells(b, "combined", threshold), threshold)
            for op, i1, i2, j1, j2 in SequenceMatcher(None, b["ref"], got, autojunk=False).get_opcodes():
                if op == "replace" and i2 - i1 == j2 - j1:
                    for x, y in zip(b["ref"][i1:i2], got[j1:j2]):
                        if y != UNKNOWN:
                            conf[(x, y)] += 1
    print(", ".join(f"{x}→{y} {n}" for (x, y), n in conf.most_common(50)))
    print("\n## Where the errors come from (cells aligned with the reference, game table)\n")
    print("| | aligned cells | character seen in table | exact match | within threshold, right | "
          "within threshold, wrong | unknown though seen |\n|---|---|---|---|---|---|---|")
    for name, rs in [("all", results)] + [(sy, [r for r in results if r["system"] == sy])
                                          for sy in sorted({r["system"] for r in results})]:
        c = Counter()
        for r in rs:
            for b in r["blocks"]:
                for label, d, mark, md, truth, seen in b["game"]:
                    if truth is None:
                        continue
                    c["n"] += 1
                    c["seen"] += bool(seen)
                    c["exact"] += d == 0 and label == truth
                    ok = label is not None and d <= threshold
                    c["right"] += ok and label == truth
                    c["wrong"] += ok and label != truth
                    c["missed"] += bool(seen) and not ok
        aligned = sum(1 for r in rs for b in r["blocks"] for x in b["game"])
        print(f"| {name} | {c['n']} of {aligned} | {pc(c['seen'], c['n'])} | {pc(c['exact'], c['n'])} | "
              f"{pc(c['right'], c['n'])} | {pc(c['wrong'], c['n'])} | {pc(c['missed'], c['n'])} |")
    secs = sorted(r["seconds"] for r in results)
    print(f"\nTime per screen (game table, reading only): median {1000 * secs[len(secs) // 2]:.1f} ms, "
          f"p90 {1000 * secs[9 * len(secs) // 10]:.1f} ms, max {1000 * secs[-1]:.0f} ms")
    secs = sorted(r.get("scan_seconds", 0) for r in results)
    print(f"Time per screen (scan, game table): median {1000 * secs[len(secs) // 2]:.1f} ms, "
          f"p90 {1000 * secs[9 * len(secs) // 10]:.1f} ms, max {1000 * secs[-1]:.0f} ms")
