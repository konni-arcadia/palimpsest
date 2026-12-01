# SPDX-License-Identifier: AGPL-3.0-only
"""The debug journal: every screen the server handles gets an ID that can be said aloud
(`1031-144315`, month, day, hour, minute, second, with `-2`, `-3` for more in the same second)
and, with `--journal DIR`, a folder `DIR/<id>/` holding the frame as received, the earlier
frames used for the key, the frame as drawn and `record.json`: what each stage found and
decided, block by block. The server shows them at `/journal`; this script prints one.

Usage: python journal.py ID [--dir DIR]    (ID or its end, e.g. 144315; DIR defaults to data/journal)
       python journal.py --list [--dir DIR]
"""

import argparse
import json
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"^\d{4}-\d{6}(-\d+)?$")
FILE = re.compile(r"^(frame|out|earlier-\d+)\.png$|^record\.json$")

# Dollars per million tokens: input, output, cache read, cache write (5 minutes).
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.2, 5.0), "claude-haiku-5-5": (0.1, 0.5, 0.01, 0.125)}
WEB_SEARCH = 0.01  # dollars per web search on the API ($10 per 1,000); a fetch costs only its tokens

_lock = threading.Lock()
_last = [None, 0]  # the last ID's second, and how many IDs it has had


def new_id(folder=None):
    """A new ID; with a folder, also one no record there has."""
    with _lock:
        now = time.strftime("%m%d-%H%M%S")
        _last[:] = [now, _last[1] + 1 if _last[0] == now else 1]
        while True:
            rid = now if _last[1] == 1 else f"{now}-{_last[1]}"
            if not folder or not (Path(folder) / rid).exists():
                return rid
            _last[1] += 1


def cost(stats):
    """The main call's price in dollars, from its tokens, or None if there was no call."""
    model = stats.get("model")
    if not model or "input_tokens" not in stats:
        return None
    if stats.get("backend") == "claude-code":
        return 0.0  # on the subscription: no charge per call (`equivalent_cost` says what the API would cost)
    price = next((p for m, p in PRICES.items() if model.startswith(m)), None)
    if price is None:
        return None
    n = (stats["input_tokens"], stats["output_tokens"], stats.get("cache_read_tokens", 0),
         stats.get("cache_write_tokens", 0))
    fast = 2 if stats.get("speed") == "fast" else 1  # fast mode: every token at twice the price
    return round(fast * sum(k * p for k, p in zip(n, price)) / 1e6 + WEB_SEARCH * stats.get("web_searches", 0), 5)


def source(record):
    """What the screen was shown from: memory, api, offline, mixed, or none."""
    kinds = {b["source"] for b in record.get("blocks", []) if not b.get("dropped")}
    if record.get("cached"):
        return "cached"
    return kinds.pop() if len(kinds) == 1 else "mixed" if kinds else "none"


def build(here=None):
    """The code the server runs: commit, whether tracked files were changed, branch and the
    checkout's folder name (a worktree's name). Read once at start; None fields when git fails.
    `here`: a folder of another checkout, to read that one instead."""
    import subprocess

    here = Path(here) if here else Path(__file__).resolve().parent

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    top = git("rev-parse", "--show-toplevel")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "--short=12", "HEAD"), "dirty": bool(status),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "checkout": Path(top).name if top else None}


class Journal:
    def __init__(self, folder, stamp=None):
        """`stamp`, when given, returns what is added to every record (the code's version and the
        settings in force)."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stamp = stamp

    def stamped(self, record):
        if self.stamp:
            try:
                return {**record, **self.stamp()}
            except Exception as e:  # the record matters more than its stamp
                return {**record, "stamp_error": repr(e)}
        return record

    def new_id(self):
        return new_id(self.folder)

    def write(self, record, frame_png, earlier=(), out=None):
        """Writes a screen's folder: `frame_png` (bytes as received), the `earlier` frames and
        `out` (arrays) as PNGs, and the record."""
        from PIL import Image

        d = self.folder / record["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "frame.png").write_bytes(frame_png)
        for i, f in enumerate(earlier, 1):
            Image.fromarray(f).save(d / f"earlier-{i}.png")
        if out is not None:
            Image.fromarray(out).save(d / "out.png")
        (d / "record.json").write_text(json.dumps(self.stamped(record), ensure_ascii=False, indent=1), encoding="utf-8")

    def note(self, record):
        """Writes a record that is not a screen (no frame): a call made for a game, such as the
        search for its names (names.py), with `"kind"` saying which."""
        d = self.folder / record["id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "record.json").write_text(json.dumps(self.stamped(record), ensure_ascii=False, indent=1), encoding="utf-8")

    def index(self, limit=None):
        """A summary of every record, or of the `limit` newest, newest first."""
        out = []
        for f in sorted(self.folder.glob("*/record.json"), reverse=True):
            if limit is not None and len(out) >= limit:
                break
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            out.append({"id": r["id"], "time": r["time"], "label": r.get("label"), "game": r.get("game"),
                        "mode": r.get("mode") or r.get("kind"),
                        "source": source(r), "blocks": len(r.get("blocks", [])), "errors": r.get("errors", []),
                        "cost": r.get("cost"), "out": (f.parent / "out.png").exists()})
        return out

    def find(self, rid):
        """The folder of a record by its ID, or by the end of it when only one record matches."""
        if ID.match(rid) and (self.folder / rid / "record.json").exists():
            return self.folder / rid
        hits = sorted(p for p in self.folder.iterdir() if p.is_dir() and rid in p.name)
        # `144315` is 1031-144315 rather than 1031-144315-2, which `144315-2` names.
        exact = [p for p in hits if p.name == rid or p.name.endswith("-" + rid)]
        return exact[0] if len(exact) == 1 else hits[0] if len(hits) == 1 else hits or None


def show(r, folder):
    """A record, readably."""
    p = print
    if "size" not in r:  # a call that is not a screen (journal.note)
        p(f"{r['id']}  {r['time']}  {r.get('label')}  {r.get('kind')}  cost ${r.get('cost')}")
        p(json.dumps({k: v for k, v in r.items() if k not in ("id", "time", "label")}, ensure_ascii=False, indent=1))
        return
    p(f"{r['id']}  {r['time']}  {r.get('label')}  {r.get('mode')}  {r['size'][1]}x{r['size'][0]}")
    p(f"folder: {folder}")
    if r.get("cached"):
        p(f"cached reply, same frame as {r.get('same_as') or 'an earlier screen'}")
    p(f"earlier frames: {r.get('earlier', 0)}" + ("" if r.get("earlier_looked") else " (not looked for)"))
    p(f"shown from: {source(r)}" + (f"  cost ${r['cost']}" if r.get("cost") is not None else ""))
    for e in r.get("errors", []):
        p(f"ERROR: {e}")
    s = r.get("stats", {})
    times = [f"{k} {v}s" for k, v in s.items() if k in ("ocr", "erase", "translate", "write")]
    if times:
        p("timings: " + ", ".join(times))
    api = {k: s[k] for k in ("model", "effort", "input_tokens", "output_tokens", "cache_read_tokens",
                             "cache_write_tokens", "stop", "added", "shortened") if k in s}
    if api:
        p("api: " + ", ".join(f"{k} {v}" for k, v in api.items()))
    lines = r.get("lines", [])
    if lines:
        p(f"\nlines ({len(lines)}):")
        for l in lines:
            flag = "" if l.get("read", True) else "  [nothing read, dropped]"
            p(f"  {l['index']:>2} {l['by']:<7} {l['box']}  {l['meiki']}{flag}")
    seen = [c for c in r.get("classic", []) if not c["covered"]]
    if seen:
        p("\nclassic finder, outside MeikiOCR's lines:")
        for c in seen:
            p(f"  {c['box']}  lines read again: {c['lines']}")
    for b in r.get("blocks", []):
        state = b["source"] + (f", dropped: {b['dropped']}" if b.get("dropped") else "")
        if "known" in b:
            state += ", key was in memory" if b["known"] else ", key new"
        p(f"\nblock {b['block']}  {b['box']}  lines {b['lines']}  ({state})")
        p(f"  key: {b['key']}")
        for x in b.get("readings", []):
            p(f"  read: meiki {x['meiki'] or '-'} | paddle {x['paddle'] or '-'} | vision {x['vision'] or '-'}")
        if b.get("speaker"):
            p(f"  speaker: {b['speaker']}")
        if b.get("japanese"):
            p(f"  japanese: {b['japanese']}")
        for t in b.get("translation_lines", []):
            p(f"  > {t}")
    if r.get("stop"):
        p(f"\nstopped: {r['stop']}")


def main():
    a = argparse.ArgumentParser(description="Print a debug journal record.")
    a.add_argument("id", nargs="?")
    a.add_argument("--dir", default=str(ROOT / "data" / "journal"))
    a.add_argument("--list", action="store_true", help="list the records, newest first")
    a.add_argument("--json", action="store_true", help="print record.json as it is")
    a = a.parse_args()
    j = Journal(a.dir)
    if a.list or not a.id:
        for r in j.index():
            print(f"{r['id']:<14} {r['game'] or '-':<24} {r['mode'] or '-':<5} {r['source']:<8} {r['blocks']} blocks"
                  + (f"  {'; '.join(r['errors'])}" if r["errors"] else ""))
        return
    found = j.find(a.id)
    if isinstance(found, list):
        sys.exit(f"{a.id} matches several records: {', '.join(p.name for p in found)}")
    if found is None:
        sys.exit(f"no record {a.id} in {a.dir}")
    r = json.loads((found / "record.json").read_text(encoding="utf-8"))
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        show(r, found)


if __name__ == "__main__":
    main()
