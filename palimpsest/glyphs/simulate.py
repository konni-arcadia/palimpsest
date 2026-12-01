# SPDX-License-Identifier: AGPL-3.0-only
"""Replay play sessions with a model as the teacher and a glyph table that takes over block by block.

Usage: python simulate.py long <teach dir> <captures dir> <sample dir> [--json out.json]
       python simulate.py corpus <corpus dir> [--games N] [--json out.json]

In play, the model that translates a screen also returns the Japanese it read and where (the
"teacher"). Here its answers are agents' readings of the captures (`teach.md`, long sessions) or
the corpus's first readings (Sonnet's, before arbitration). Captures are replayed in play order,
one game at a time, with an empty table at the start:

- **Local or teacher.** A block whose cells, cut in one of the game's learnt ways, all match a
  confirmed fingerprint is read locally. A fingerprint is confirmed when at least N teacher
  labels agree on it and they make three quarters of its labels. Any other block goes to the
  teacher.
- **Learning.** Each block the teacher reads labels its cells: the teacher's text gives, line by
  line, how many glyphs there are, and the way of cutting (grid pitch or glyph width) is the one
  whose cells come out as many as the characters, the one that has agreed most often so far in
  this game. That running tally is also how the game's ways of cutting are learnt: the teacher's
  text length and box fix the cell grid.
- **Audit.** Every K-th locally read block is also sent to the teacher. When the local reading and
  the teacher disagree on more than T of the last W audits, every block goes back to the teacher
  for the next F captures.
- **Windows (stage 3).** The teacher's boxes are gathered into the game's windows (boxes that
  overlap by half their union). On each capture, before the teacher, every window seen twice or more is read locally;
  a window whose cells are all known and confirmed is a block found without the model.

Measured along the session: share of blocks read locally, captures read without any image call,
character error of the combined reader (on the test captures' reference blocks, long sessions;
on every reference block, corpus), audits and their disagreement. Teacher errors can be injected:
random substitutions, or systematic ones (a character always read as a look-alike).
"""

import argparse
import json
import multiprocessing
import random
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from palimpsest.glyphs.score import JAPANESE, edits, norm, xyxy  # noqa: E402

from palimpsest.glyphs.glyphs import Table, cells  # noqa: E402
from palimpsest.glyphs import leave_out  # noqa: E402
from palimpsest.glyphs.leave_out import BATCHES, CONFIGS, MARK_CODES, UNKNOWN, align, block_lines, masks, units  # noqa: E402

from palimpsest.glyphs import forced  # noqa: E402
from palimpsest.glyphs import sweep  # noqa: E402

THRESHOLD = 0.1       # a cell takes a fingerprint's label when at most this share of pixels differ
SHARE = 0.75          # a confirmed fingerprint's majority label holds this share of its labels
WAYS = 3              # ways of cutting kept per game for local reading
CHECKPOINTS = (10, 25, 50, 100, 200, 300, 400, 600, 800)
SIMILAR = str.maketrans("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ", "あいうえおつやゆよわアイウエオツヤユヨワ")


class TeachTable(Table):
    trace = None    # a set while a reading is traced: the fingerprints whose label it took

    def label(self, i):
        if self.trace is not None and i >= 0:
            self.trace.add(i)
        return super().label(i)

    def find(self, mask):
        """(index, distance) of the nearest fingerprint, as Table.match; (-1, 1.0) when none."""
        key = (mask.shape, np.packbits(mask).tobytes())
        if key in self.exact and self.labels[self.exact[key]]:
            return self.exact[key], 0.0
        h, w = mask.shape
        ink = int(mask.sum())
        best, bi = 1.0, -1
        for dh in (-1, 0, 1):
            for dw in (-1, 0, 1):
                got = self.by_shape.get((h + dh, w + dw))
                if not got:
                    continue
                idx, stack = got
                H, W = max(h, h + dh) + 2, max(w, w + dw) + 2
                es = np.zeros((len(idx), H, W), bool)
                es[:, 1:1 + h + dh, 1:1 + w + dw] = stack
                q = np.zeros((H + 2, W + 2), bool)
                q[2:2 + h, 2:2 + w] = mask
                diffs = np.stack([np.count_nonzero(es ^ q[None, dy:dy + H, dx:dx + W], axis=(1, 2))
                                  for dy in (0, 1, 2) for dx in (0, 1, 2)]).min(0)
                d = diffs / np.maximum(1, np.maximum(ink, np.array([self.ink[i] for i in idx])))
                d[[not self.labels[i] for i in idx]] = 2.0
                j = int(d.argmin())
                if d[j] < best:
                    best, bi = float(d[j]), idx[j]
        return bi, best

    def confirmed(self, i, n):
        ls = self.labels[i]
        top = max(ls.values())
        return top >= n and top >= SHARE * sum(ls.values())


# Loading ----------------------------------------------------------------------------------------

def teacher_blocks(answer, scale):
    return [{"box": [v / scale for v in b["box"]], "text": b.get("text") or ""}
            for b in answer.get("blocks", []) if b.get("box") and len(b["box"]) == 4
            and b["box"][2] > 0 and b["box"][3] > 0 and JAPANESE.search(norm(b.get("text") or ""))]


def truth_blocks(ref, scale):
    return [{"box": [v / scale for v in b["box"]], "text": b["text"]} for b in ref.get("blocks", [])
            if b.get("translate") and b.get("box") and not b.get("unreadable")
            and "?" not in (b.get("text") or "") and JAPANESE.search(norm(b.get("text") or ""))]


def load_long(teach, captures, sample):
    refs = {}
    for line in open(sample / "sample.jsonl", encoding="utf-8"):
        s = json.loads(line)
        p = sample / "sonnet" / f"{s['id']}.json"
        if p.exists():
            refs[s["source"].split("captures/", 1)[1]] = truth_blocks(json.loads(p.read_text(encoding="utf-8")), s["scale"])
    games = {}
    for gdir in sorted(p for p in (teach / "teacher").iterdir() if p.is_dir()):
        system, game = gdir.name.split("-", 1)
        screens = []
        for ans in sorted(gdir.glob("*.json")):
            rel = f"{system}/{game}/{ans.stem}.png"
            screens.append({"screen": rel, "src": str(captures / rel),
                            "teacher": teacher_blocks(json.loads(ans.read_text(encoding="utf-8")), 3),
                            "truth": refs.get(rel)})
        games[f"{system}/{game}"] = screens
    return games


# Teacher errors ---------------------------------------------------------------------------------

def look_alike(c, chars):
    """A character a reader confuses with c: the voiced or plain kana, the small or large kana,
    the other kana script, or a random known character."""
    d = unicodedata.normalize("NFD", c)
    if len(d) == 2:
        return d[0]
    if c.translate(SIMILAR) != c:
        return c.translate(SIMILAR)
    o = ord(c)
    if 0x3041 <= o <= 0x3096:
        return chr(o + 0x60)
    if 0x30A1 <= o <= 0x30F6:
        return chr(o - 0x60)
    return random.Random(o).choice(chars) if chars else c


class Teacher:
    """The teacher's answers, with injected errors: `random` replaces each character with a
    random one at the given rate; `systematic` picks characters at random until they make that
    share of the characters read in the game, and always reads them as a look-alike."""

    def __init__(self, mode, rate, chars, seed):
        self.mode, self.rate, self.rng = mode, rate, random.Random(seed)
        self.chars = sorted(chars)
        self.always = {}
        if mode == "systematic":
            order = self.chars[:]
            random.Random(seed + 1).shuffle(order)
            share, total = 0, sum(chars.values())
            for c in order:
                if share >= rate * total:
                    break
                self.always[c] = look_alike(c, self.chars)
                share += chars[c]

    def read(self, text):
        if self.mode == "random" and self.rate:
            return "".join(self.rng.choice(self.chars) if c.strip() and self.rng.random() < self.rate else c
                           for c in text)
        if self.always:
            return "".join(self.always.get(c, c) for c in text)
        return text


# Blocks -----------------------------------------------------------------------------------------

def use_background():
    """Read blocks also on the window background's family of colours (letters and outlines as
    ink), and cut cells also at a fixed pitch from a line's first ink."""
    global CONFIGS
    leave_out.POLARITIES = (1, -1, 0)
    CONFIGS = CONFIGS + [("start", p) for p in range(5, 33)]


def prepare(screen):
    """Ink masks of the teacher's and the reference's blocks, and, per teacher block, the ways of
    cutting whose cells match its text's length (they do not depend on the table)."""
    blocks = screen["teacher"] + (screen["truth"] or [])
    masks({"src": screen["src"], "blocks": blocks})
    for b in blocks:
        b["cells"] = {}


def cut(block, cfg, p):
    key = (cfg, p)
    if key not in block["cells"]:
        block["cells"][key] = cells(block["masks"][p], cfg[1], cfg[0])
    return block["cells"][key]


def alignments(block, text, strict=False):
    """{cfg: (polarity, [(cell, label, mark)])} for each way of cutting whose cells match the
    text's characters, line by line or all together. `strict` takes line by line only: when the
    lines differ (a status panel whose text the teacher wrote in other lines), matching the
    totals shifts the labels by a cell or more."""
    ref_lines = block_lines(text)
    out = {}
    if not ref_lines or "?" in norm(text):
        return out
    for cfg in CONFIGS:
        for p in block["masks"]:
            lines = cut(block, cfg, p)
            if strict:
                detached = any(l["dakuten_row"] for l in lines)
                if len(lines) != len(ref_lines) or any(len(l["cells"]) != len(units(t, detached))
                                                       for l, t in zip(lines, ref_lines)):
                    continue
            got = align(lines, ref_lines)
            if got and len(got) > len(out.get(cfg, (0, []))[1]):
                out[cfg] = (p, got)
    return out


class Memory:
    """What one game has taught: its glyph table, how its text is cut, and its windows."""

    def __init__(self, forced=False, by_line=False):
        # True: group ink pieces to the text when no fixed cut fits (forced.py); "sweep": learn
        # and read by sweeping the known glyphs (sweep.py) only; "hybrid": as True, and read by
        # sweeping a block neither the fixed cuts nor the pieces read whole.
        self.forced = forced
        self.by_line = by_line     # pieces learn line by line, never a character across lines
        self.table = TeachTable()
        self.cut_tally = Counter()
        self.windows = []          # {"box": xyxy, "hits": n, "cuts": Counter}
        self.widths = {}           # fingerprint -> width, for the sweep's usual glyph width

    def ways(self):
        ranked = sorted(self.cut_tally, key=lambda c: (self.cut_tally[c], c[0] == "grid", -c[1]), reverse=True)
        grids = [c for c in ranked if c[0] == "grid"]
        out = [c for c in ranked if c[0] == "gaps"][:1] + grids[:1]
        out += [c for c in grids[1:] if abs(c[1] - grids[0][1]) >= 2][:WAYS - 2]
        return out + [c for c in ranked if c[0] == "start"][:1]

    def learn(self, block, text, rec=None):
        """Label the block's cells from the teacher's text. Returns the way of cutting used."""
        if self.forced == "sweep":
            self.learn_sweep(block, text, rec)
            return None
        al = alignments(block, text, strict=self.forced)
        if self.by_line:
            # A way of cutting that would give a confirmed fingerprint another label has cut the
            # line wrong while the counts agree (a glyph split in two, two joined in one).
            al = {cfg: v for cfg, v in al.items() if not self.contradicts(v[1])}
        if rec is not None:
            ways = set(self.ways())
            rec["learn_blocks"] += 1
            rec["learn_aligned"] += bool(al)
            rec["learn_new_cut"] += bool(al) and not ways & set(al)
        if not al:
            if self.forced:
                self.learn_forced(block, text, rec)
            return None
        self.cut_tally.update(al.keys())
        cfg = max(al, key=lambda c: (self.cut_tally[c], c[0] == "grid", -c[1]))
        for cell, label, mark in al[cfg][1]:
            self.table.add(cell["mask"], label)
            if mark and cell["dmask"] is not None:
                self.table.add(cell["dmask"], mark)
        return cfg

    def contradicts(self, cells):
        t = self.table
        for cell, label, _ in cells:
            i, d = t.find(cell["mask"])
            if i >= 0 and d <= THRESHOLD and t.confirmed(i, 2) and t.label(i) != label:
                return True
        return False

    def unlearn(self, block, n):
        """Take back every label the block's local reading used (an audit found it wrong): the
        fingerprints are learnt again from the teacher's next readings."""
        t = self.table
        t.trace = set()
        self.read(block, n)
        used, t.trace = t.trace, None
        for i in used:
            t.labels[i] = {}
        return len(used)

    def pitch(self):
        grids = [c for c in self.ways() if c[0] == "grid"]
        return grids[0][1] if grids else 8

    def learn_forced(self, block, text, rec):
        """Label the cells of a block no fixed cut fits by grouping its ink pieces into the
        teacher's characters; kept only when the grouping fits well (cost per character)."""
        text_lines = block_lines(text)
        chars = [c for l in text_lines for c in l]
        best = None
        for p in block["masks"]:
            lines = forced.pieces(block, p, self.pitch())
            if self.by_line:
                got = forced.align_lines(lines, text_lines, self.table, THRESHOLD) if lines else None
            else:
                got = forced.align_text(lines, chars, self.table, THRESHOLD) if lines else None
            if got and (best is None or got[0] < best[0]):
                best = got
        if best is None or best[0] > 0.6:
            return
        if rec is not None:
            rec["learn_forced"] += 1
        for mask, char, known, c in best[1]:
            if known or c < 1.0:
                self.table.add(mask, char)

    def glyph_width(self):
        """Median width of the confirmed full-width glyphs, None before there are enough."""
        ws = [self.widths[i] for i in range(len(self.table.labels))
              if i in self.widths and self.table.labels[i] and self.table.confirmed(i, 2)
              and ord(self.table.label(i)) >= 0x2E80]
        return float(np.median(ws)) if len(ws) >= 5 else None

    def learn_sweep(self, block, text, rec):
        """Lay the teacher's text over the columns, the known glyphs found by sweeping as
        anchors (sweep.py); kept when it fits well."""
        text_lines = block_lines(text)
        if not text_lines or "?" in norm(text):
            return
        best = None
        for p in block["masks"]:
            got = sweep.align_text(sweep.lines(block, p, self.pitch()), text_lines, self.table,
                                   THRESHOLD, self.glyph_width())
            if got and (best is None or got[0] < best[0]):
                best = got
        if rec is not None:
            rec["learn_blocks"] += 1
        if best is None or best[0] > sweep.KEEP:
            return
        if rec is not None:
            rec["learn_forced"] += 1
        for mask, char, known, c in best[1]:
            if known or c < 1.0:
                self.table.add(mask, char)
                self.widths[self.table.exact[(mask.shape, np.packbits(mask).tobytes())]] = mask.shape[1]

    def window(self, box):
        b = xyxy(box)
        for w in self.windows:
            if iou(b, w["box"]) >= 0.5:
                return w
        return None

    def see_window(self, box, cfg):
        b = xyxy(box)
        w = self.window(box)
        if w is None:
            w = {"box": b, "hits": 0, "cuts": Counter()}
            self.windows.append(w)
        else:
            w["box"] = (min(w["box"][0], b[0]), min(w["box"][1], b[1]), max(w["box"][2], b[2]), max(w["box"][3], b[3]))
        w["hits"] += 1
        if cfg:
            w["cuts"][cfg] += 1

    def read(self, block, n, cfgs=None):
        """The block read locally: (text, every cell known and confirmed). Unknown or unconfirmed
        cells are UNKNOWN in the text."""
        best = None
        t = self.table
        if self.forced == "sweep":
            for p in block["masks"]:
                labels, whole = sweep.read(sweep.lines(block, p, self.pitch()), t, THRESHOLD,
                                           lambda i: t.confirmed(i, n))
                if labels and (best is None or (whole, -labels.count(None)) > best[0]):
                    best = ((whole, -labels.count(None)), "".join(l or UNKNOWN for l in labels), whole)
            return (best[1], best[2]) if best else ("", False)
        for cfg in cfgs or self.ways():
            for p in block["masks"]:
                out = []
                for line in cut(block, cfg, p):
                    for c in line["cells"]:
                        i, d = t.find(c["mask"])
                        ok = i >= 0 and d <= THRESHOLD and t.confirmed(i, n)
                        label = t.label(i) if ok else UNKNOWN
                        if ok and c["dmask"] is not None:
                            j, dj = t.find(c["dmask"])
                            mark = t.label(j) if j >= 0 and dj <= THRESHOLD and t.confirmed(j, n) else None
                            if mark in MARK_CODES:
                                label = unicodedata.normalize("NFC", label + MARK_CODES[mark])
                        out.append((label, ok, d))
                if not out:
                    continue
                score = (sum(not ok for _, ok, _ in out) / len(out), np.mean([d for *_, d in out]), -len(out))
                if best is None or score < best[0]:
                    best = (score, "".join(l for l, *_ in out), all(ok for _, ok, _ in out))
        if self.forced and not (best and best[2]):
            for p in block["masks"]:
                lines = forced.pieces(block, p, self.pitch())
                if not lines:
                    continue
                labels, whole = forced.read_pieces(lines, t, THRESHOLD, lambda i: t.confirmed(i, n))
                if whole and labels:
                    return "".join(labels), True
        if self.forced == "hybrid" and not (best and best[2]):
            for p in block["masks"]:
                labels, whole = sweep.read(sweep.lines(block, p, self.pitch()), t, THRESHOLD,
                                           lambda i: t.confirmed(i, n))
                if whole and labels:
                    return "".join(labels), True
        return (best[1], best[2]) if best else ("", False)


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def overlap(a, b):
    """Area of the intersection over the smaller box's area."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def text_in(blocks, box, texts):
    """The teacher's text for a reference box: its blocks that lie mostly inside, top to bottom."""
    r = xyxy(box)
    got = [(b["box"][1], b["box"][0], t) for b, t in zip(blocks, texts) if overlap(xyxy(b["box"]), r) >= 0.5
           and inter_share(xyxy(b["box"]), r) >= 0.5]
    return norm("".join(t for *_, t in sorted(got)))


def inter_share(a, r):
    """Share of box a inside box r."""
    w, h = min(a[2], r[2]) - max(a[0], r[0]), min(a[3], r[3]) - max(a[1], r[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


# Session ----------------------------------------------------------------------------------------

def run(screens, policy, teacher):
    n, k, w_audit, t_health, f_back = (policy[x] for x in ("n", "k", "w", "t", "f"))
    mem = Memory(policy.get("forced", False), policy.get("by_line", False))
    audits, since_audit, fallback = deque(maxlen=w_audit), 0, 0
    log = []
    for idx, s in enumerate(screens):
        rec = Counter()
        said = [teacher.read(b["text"]) for b in s["teacher"]]
        # Stage 3: windows read before the teacher.
        found = []
        seen = [w for w in mem.windows if w["hits"] >= 2]
        wbs = [{"box": [w["box"][0], w["box"][1], w["box"][2] - w["box"][0], w["box"][3] - w["box"][1]], "cells": {}}
               for w in seen]
        if wbs:
            masks({"src": s["src"], "blocks": wbs})
        for w, wb in zip(seen, wbs):
            cfgs = [c for c, _ in w["cuts"].most_common(1)] + mem.ways()
            text, whole = mem.read(wb, n, cfgs)
            if whole and text:
                found.append((w, norm(text)))
        covered = 0
        for b, t in zip(s["teacher"], said):
            hit = [f for f in found if inter_share(xyxy(b["box"]), f[0]["box"]) >= 0.5]
            covered += bool(hit)
        rec["blocks"] = len(s["teacher"])
        rec["window_found"] = len(found)
        rec["window_covered"] = covered
        # Stage 4: block by block, on the teacher's boxes.
        local_texts = []
        for b, t in zip(s["teacher"], said):
            text, whole = mem.read(b, n) if not fallback else ("", False)
            go_teacher = not whole
            if whole:
                rec["local"] += 1
                rec["local_agree"] += norm(text) == norm(t)
                since_audit += 1
                if k and since_audit >= k:
                    since_audit = 0
                    rec["audits"] += 1
                    bad = norm(text) != norm(t)
                    rec["audit_bad"] += bad
                    if bad and policy.get("unlearn"):
                        rec["unlearnt"] += mem.unlearn(b, n)
                    audits.append(bad)
                    go_teacher = True
                    if len(audits) >= min(5, w_audit) and sum(audits) / len(audits) > t_health:
                        fallback = f_back
                        rec["fallbacks"] += 1
                        audits.clear()
            if go_teacher:
                rec["teacher"] += 1
            cfg = mem.learn(b, t, rec) if go_teacher else None
            mem.see_window(b["box"], cfg)
            local_texts.append(text if whole else None)
        rec["image_call"] = int(rec["teacher"] > 0 or not s["teacher"])
        rec["windows_only"] = int(bool(s["teacher"]) and covered == len(s["teacher"]))
        # Reference blocks (tests): combined reader vs teacher alone.
        if s["truth"]:
            for r in s["truth"]:
                ref = norm(r["text"])
                teach = text_in(s["teacher"], r["box"], said)
                text, whole = mem.read(r, n) if "masks" in r else ("", False)
                comb = norm(text) if whole and not fallback else teach
                rec["ref_chars"] += len(ref)
                rec["ref_teacher"] += edits(ref, teach)
                rec["ref_combined"] += edits(ref, comb)
                rec["ref_blocks"] += 1
                rec["ref_local"] += bool(whole and not fallback)
                rec["ref_local_chars"] += len(ref) if whole and not fallback else 0
                rec["ref_local_err"] += edits(ref, norm(text)) if whole and not fallback else 0
        if fallback:
            fallback -= 1
            rec["in_fallback"] = 1
        rec["shapes"] = len(mem.table)
        log.append(dict(rec))
    return log, mem


def curve(log, checkpoints=CHECKPOINTS):
    """Totals between checkpoints (captures 1-10, 11-25, ...)."""
    out, prev = [], 0
    for c in list(checkpoints) + [len(log)]:
        c = min(c, len(log))
        if c <= prev:
            continue
        t = Counter()
        for r in log[prev:c]:
            t.update(r)
        out.append({"from": prev + 1, "to": c, **t, "shapes": log[c - 1]["shapes"]})
        prev = c
    return out


def total(log):
    t = Counter()
    for r in log:
        t.update(r)
    t["captures"] = len(log)
    return t


def variant_job(args):
    name, screens, chunk, background = args
    if background:
        use_background()
    for s in screens:
        prepare(s)
    chars = Counter(c for s in screens for b in s["teacher"] for c in norm(b["text"]))
    out = {}
    for label, policy, noise in chunk:
        teacher = Teacher(noise[0], noise[1], chars, seed=7)
        log, mem = run(screens, policy, teacher)
        out[label] = {"policy": policy, "noise": noise, "total": dict(total(log)), "curve": curve(log),
                      "ways": [list(c) for c in mem.ways()], "windows": len([w for w in mem.windows if w["hits"] >= 2])}
    return name, out


BASE = {"n": 2, "k": 10, "w": 20, "t": 0.2, "f": 10}
RECOMMENDED = {"n": 2, "k": 20, "w": 20, "t": 0.35, "f": 10}
FORCED = {**RECOMMENDED, "forced": True}
SWEEP = {**RECOMMENDED, "forced": "sweep"}
HYBRID = {**RECOMMENDED, "forced": "hybrid"}   # pieces, then the sweep as a last way of reading
# Pieces learnt line by line, and no fixed cut that contradicts a confirmed fingerprint.
BY_LINE = {**HYBRID, "by_line": True}
UNLEARN = {**HYBRID, "unlearn": True}     # an audit that disagrees takes back the labels used
BOTH = {**HYBRID, "by_line": True, "unlearn": True}


def variants(which="all"):
    if which == "by_line":
        return [("+ by line", BY_LINE, ("none", 0))]
    if which == "forced":
        return [("recommended", RECOMMENDED, ("none", 0)), ("forced", FORCED, ("none", 0)),
                ("forced, n=1", {**FORCED, "n": 1}, ("none", 0)),
                ("systematic 5%, forced", FORCED, ("systematic", 0.05)),
                ("random 5%, forced", FORCED, ("random", 0.05)),
                ("random 5%, recommended", RECOMMENDED, ("random", 0.05)),
                ("sweep", SWEEP, ("none", 0)), ("forced + sweep", HYBRID, ("none", 0)),
                ("+ by line", BY_LINE, ("none", 0)), ("+ unlearn on audit", UNLEARN, ("none", 0))]
    v = [("base", BASE, ("none", 0))]
    for n in (1, 3, 5):
        v.append((f"n={n}", {**BASE, "n": n}, ("none", 0)))
    for t in (0.3, 0.4):
        v.append((f"t={t}", {**BASE, "t": t}, ("none", 0)))
    v.append(("recommended", RECOMMENDED, ("none", 0)))
    for k in (0, 5, 20, 50):
        if k == BASE["k"]:
            continue
        v.append((f"k={k}", {**BASE, "k": k}, ("none", 0)))
    for mode in ("random", "systematic"):
        for rate in (0.02, 0.05, 0.1):
            v.append((f"{mode} {rate:.0%}", BASE, (mode, rate)))
            v.append((f"{mode} {rate:.0%}, n=1", {**BASE, "n": 1}, (mode, rate)))
            v.append((f"{mode} {rate:.0%}, k=0", {**BASE, "k": 0}, (mode, rate)))
            v.append((f"{mode} {rate:.0%}, recommended", RECOMMENDED, (mode, rate)))
    return v


def pc(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def report(out):
    for g, res in out.items():
        b = res.get("forced") or res.get("recommended") or res.get("base") or next(iter(res.values()))
        print(f"## {g}: {b['total']['captures']} captures (curve: {next((k for k in ('forced', 'recommended', 'base') if k in res), next(iter(res)))} policy), ways {b['ways']}, {b['windows']} windows\n")
        print("| captures | blocks | read locally | local = teacher | captures with no image call | "
              "blocks found by windows | fingerprints | audits (disagree) | ref. error: teacher, combined |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c in b["curve"]:
            print(f"| {c['from']}-{c['to']} | {c.get('blocks', 0)} | {pc(c.get('local', 0), c.get('blocks', 0))} | "
                  f"{pc(c.get('local_agree', 0), c.get('local', 0))} | "
                  f"{pc(c['to'] - c['from'] + 1 - c.get('image_call', 0), c['to'] - c['from'] + 1)} | "
                  f"{pc(c.get('window_covered', 0), c.get('blocks', 0))} | {c['shapes']} | "
                  f"{c.get('audits', 0)} ({c.get('audit_bad', 0)}) | "
                  f"{pc(c.get('ref_teacher', 0), c.get('ref_chars', 0))}, {pc(c.get('ref_combined', 0), c.get('ref_chars', 0))} |")
        t = b["total"]
        print(f"\nTeacher blocks learnt from: {t.get('learn_blocks', 0)}, whose text matched a way of cutting: "
              f"{pc(t.get('learn_aligned', 0), t.get('learn_blocks', 0))}, only a way not yet among the game's: "
              f"{pc(t.get('learn_new_cut', 0), t.get('learn_blocks', 0))}, by grouping ink pieces instead: "
              f"{pc(t.get('learn_forced', 0), t.get('learn_blocks', 0))}.")
        print("\n| variant | read locally | local = teacher | no image call | audits (disagree) | fallbacks | "
              "ref. error: teacher, combined, local blocks |")
        print("|---|---|---|---|---|---|---|")
        for name, r in res.items():
            t = r["total"]
            print(f"| {name} | {pc(t.get('local', 0), t.get('blocks', 0))} | {pc(t.get('local_agree', 0), t.get('local', 0))} | "
                  f"{pc(t['captures'] - t.get('image_call', 0), t['captures'])} | {t.get('audits', 0)} ({t.get('audit_bad', 0)}) | "
                  f"{t.get('fallbacks', 0)} | {pc(t.get('ref_teacher', 0), t.get('ref_chars', 0))}, "
                  f"{pc(t.get('ref_combined', 0), t.get('ref_chars', 0))}, "
                  f"{pc(t.get('ref_local_err', 0), t.get('ref_local_chars', 0))} |")
        print()
