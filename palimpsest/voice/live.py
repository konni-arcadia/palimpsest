# SPDX-License-Identifier: AGPL-3.0-only
"""Subtitles for what a game says, live: the wrapper core's sound in, subtitles on its overlay.

    python live.py --voice http://127.0.0.1:4420 --target fr --glossary glossary.fr.json
                   [--seed voice.json] [--learn] [--backend claude-code] [--log live.jsonl]

Every TICK it reads the sound the wrapper core wrote since the last time (audioring.py), and:
1. with a seed (voiceseed.py), looks for the lines it holds: a line found is shown at its start,
   from the seed, with no recognition and no translation;
2. sends the sound to the voice server on the GPU host (voice_server.py: voice activity, then
   speech recognition) and gets the lines it finished; a line the seed already showed is left;
3. translates the new lines (translate.py: the names, the lines before), one call in flight at
   a time, the lines heard meanwhile together in the next, and shows each as soon as it is
   back, for as long as it was said (at least MIN_SHOW; the earlier lines of a batch briefly);
4. with --learn, adds each new line to the seed, its print taken from the sound kept.

Every failure reaches the in-game indicator (overlay.tell): the voice server unreachable
(ERR_NET), a line that cannot be translated (ERR_FAIL), a subtitle later than SLOW (ERR_SLOW).
Times are in seconds of the game's sound (the ring's samples), which is the game's clock: a
paused game does not move them.

The overlay file is the server's (palimpsest/server.py) in play: run alone, this process stands
in for it, and the two must not run on the same overlay at once. The server runs the same `Live`
itself (palimpsest/voicesubs.py), on a thread, with its own overlay (`overlay_obj`) and the game
it plays (`context`: the seed's file of voiced lines, the glossary, the target language).
"""

import argparse
import json
import queue
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from palimpsest.voice import voiceseed  # noqa: E402
from palimpsest.voice.audioring import AudioRing  # noqa: E402
from palimpsest.voice.subtitles import fonts, subtitle  # noqa: E402

def spike_translate():
    """This spike's translate.py, by its path: in the server, `translate` is another module's."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("voice_translate", HERE / "translate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


WORDS = re.compile(r"[^\W_]")  # a letter or a digit, of any script

TICK = 0.1       # seconds between two reads of the ring
POST = 0.2       # seconds of sound sent to the voice server at a time, at least
MIN_SHOW = 1.5   # seconds a subtitle stays at least
SLOW = 6.0       # a subtitle later than this after its line ended is shown, and the indicator warns
MOST_PRINTS = 4  # prints of one line kept from other plays, the latest
PLACE = 0.5      # seconds between two placements of a subtitle shown
KEEP = 90        # seconds of sound kept for the prints of the lines learnt


class Live:
    def __init__(self, args):
        from palimpsest.overlay import ERR_FAIL, ERR_NET, ERR_SLOW, Overlay
        self.errs = {"net": ERR_NET, "fail": ERR_FAIL, "slow": ERR_SLOW}
        self.args = args
        self.ring = AudioRing(args.audio) if args.audio else AudioRing()
        self.own_overlay = getattr(args, "overlay_obj", None) is None
        self.overlay = (Overlay(args.overlay) if args.overlay else Overlay()) if self.own_overlay else args.overlay_obj
        self.face = fonts([(p.rsplit(":", 1)[0], int(p.rsplit(":", 1)[1])) for p in args.font])
        self.context = getattr(args, "context", None)  # () -> (seed file, glossary, target), the server's
        self.stopped = threading.Event()
        self.load_seed(Path(args.seed) if args.seed else None)
        self.glossary = json.loads(Path(args.glossary).read_text(encoding="utf-8")) if args.glossary else {}
        self.screen = []  # [(Japanese, translation)] the game showed on screen (the server's)
        self.client = None
        self.history = []
        self.lock = threading.Lock()
        self.plan = []          # [(show, hide, text, source)] in seconds of the game's sound
        self.from_seed_spans = []  # (start, end) of the lines the seed showed, the last minute
        self.shown = None
        self.where, self.placed_at = None, 0.0  # the glass of the subtitle shown, and when it was placed
        self.pending = np.zeros((0,), np.int16)  # mono at the ring's rate, not sent yet
        self.pending_at = None
        self.kept = np.zeros(0, np.float32)      # mono at voiceseed.RATE, for the prints
        self.kept_base = 0
        self.carry, self.carry_at = np.zeros(0, np.int16), None
        self.now = 0.0
        self.told = {}
        self.log = open(args.log, "a", encoding="utf-8") if args.log else None
        self.queue = queue.Queue()
        threading.Thread(target=self.translating, daemon=True).start()

    def load_seed(self, path):
        self.seed_path = path
        self.seed = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() \
            else {"version": 1, "lines": []}
        self.matcher = voiceseed.Matcher(self.seed["lines"]) if self.seed["lines"] else None
        self.match_origin, self.match_end = 0.0, None  # the matcher counts from the first sound it was fed

    def follow_game(self):
        """The server's game, glossary and language, as they are now (another game: its seed)."""
        seed_path, glossary, target, *rest = self.context()
        self.screen = rest[0] if rest else []
        if seed_path != self.seed_path:
            with self.lock:
                self.load_seed(seed_path)
                self.history = []
            self.note(event="game", seed=str(seed_path), lines=len(self.seed["lines"]))
        self.glossary, self.args.target = glossary or {}, target or self.args.target

    def note(self, **kw):
        kw["wall"] = round(time.time(), 3)
        if self.log:
            self.log.write(json.dumps(kw, ensure_ascii=False) + "\n")
            self.log.flush()
        if getattr(self.args, "say", None):
            self.args.say(kw)
        else:
            print(json.dumps(kw, ensure_ascii=False), flush=True)

    def tell(self, what, detail):
        """The indicator's error, at most once every 5 s for each kind; always in the log."""
        self.note(event="error", kind=what, detail=str(detail))
        if time.time() - self.told.get(what, 0) > 5:
            self.told[what] = time.time()
            self.overlay.tell(self.errs[what])

    # --- the loop ---------------------------------------------------------------------------

    def run(self):
        # An overlay on file from the start: the indicator's events are bits flipped in it
        # (Overlay.tell), lost while there is none.
        if self.own_overlay:
            self.overlay.hide(animate=False)
            self.overlay.heartbeat()
        while not self.stopped.is_set():
            t0 = time.time()
            try:
                if self.context:
                    self.follow_game()
                self.step()
            except Exception as e:  # never a silent stop
                self.tell("fail", f"{type(e).__name__}: {e}")
            time.sleep(max(0.0, TICK - (time.time() - t0)))
        self.overlay.hide()

    def stop(self):
        self.stopped.set()

    def step(self):
        samples, start = self.ring.read()
        rate = getattr(self.ring, "rate", None)
        if not rate:
            return
        if len(samples):
            mono = samples.mean(1).astype(np.int16)
            self.now = (start + len(samples)) / rate
            # The prints' sound is taken down by a whole factor: what does not fill one waits for
            # the next read, so the stream at RATE has no gap.
            k = int(round(rate / voiceseed.RATE))
            if self.carry_at is not None and self.carry_at + len(self.carry) == start:
                whole, at = np.concatenate([self.carry, mono]), self.carry_at
            else:
                whole, at = mono, start
            cut = len(whole) // k * k
            self.carry, self.carry_at = whole[cut:], at + cut
            x = voiceseed.down(whole[:cut], rate)
            down_at = at
            if self.pending_at is None or start != self.pending_at + len(self.pending):
                self.pending, self.pending_at = mono, start
            else:
                self.pending = np.concatenate([self.pending, mono])
            self.keep(x, down_at, rate)
            if self.matcher:
                if self.match_end is None or abs(down_at / rate - self.match_end) > 0.05:  # a new stream
                    self.matcher = voiceseed.Matcher(self.seed["lines"])
                    self.match_origin = down_at / rate
                self.match_end = (down_at + len(x) * k) / rate
                for i, at, votes in self.matcher.feed(x):
                    self.from_seed(i, self.match_origin + at, votes)
            if self.args.voice and len(self.pending) >= POST * rate:
                self.post(rate)
        self.draw()

    def keep(self, x, start, rate):
        at = start // int(round(rate / voiceseed.RATE))
        if at != self.kept_base + len(self.kept):
            self.kept, self.kept_base = x, at
        else:
            self.kept = np.concatenate([self.kept, x])
        most = KEEP * voiceseed.RATE
        if len(self.kept) > most:
            self.kept_base += len(self.kept) - most
            self.kept = self.kept[-most:]

    # --- the seed ---------------------------------------------------------------------------

    def on_screen(self, japanese):
        """The game shows this line in a box, translated now: no subtitle (the server's)."""
        f = getattr(self.args, "on_screen", None)
        return bool(f and f(japanese))

    def from_seed(self, i, at, votes):
        ln = self.seed["lines"][i]
        text = ln["translations"].get(self.args.target)
        if not text:
            return
        if self.on_screen(ln.get("japanese")):
            return self.note(event="on_screen", line=ln["id"], start=round(at, 2), text=text)
        with self.lock:  # the same words kept twice (cut at two places): one subtitle
            twice = any(a <= at + 0.3 and at < b - 0.3 for a, b in self.from_seed_spans)
        if twice:
            return self.note(event="seed_again", line=ln["id"], start=round(at, 2))
        with self.lock:
            self.plan.append((at, at + max(MIN_SHOW, ln["duration"]) + 0.3, text, f"seed:{ln['id']}"))
            self.from_seed_spans = [(a, b) for a, b in self.from_seed_spans if b > self.now - 60]
            self.from_seed_spans.append((at, at + ln["duration"]))
        self.note(event="seed", line=ln["id"], start=round(at, 2), heard_at=round(self.now, 2), votes=votes,
                  ahead=round(at - self.now, 2), text=text)

    def covered(self, start, end):
        """Most of this stretch was said by lines the seed showed (the voice server cuts its
        lines at other places than the seed's)."""
        with self.lock:
            spans = [(a, b) for a, b in self.from_seed_spans if b > start and a < end]
        said = sum(min(b, end) - max(a, start) for a, b in spans)
        return said >= 0.5 * max(0.1, end - start)

    # --- recognition and translation --------------------------------------------------------

    def post(self, rate):
        req = urllib.request.Request(self.args.voice.rstrip("/") + "/audio", data=self.pending.tobytes(),
                                     headers={"X-Start": str(self.pending_at), "X-Rate": str(int(rate)),
                                              "Content-Type": "application/octet-stream"})
        self.pending_at += len(self.pending)
        self.pending = self.pending[:0]
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                got = json.loads(r.read())
        except Exception as e:
            return self.tell("net", f"voice server: {type(e).__name__}: {e}")
        if got.get("error"):
            self.tell("fail", f"voice server: {got['error']}")
        for line in got.get("lines", []):
            line["received"] = round(self.now, 2)
            if line.get("error"):
                self.tell("fail", f"recognition: {line['error']}")
                continue
            # A cry or a breath comes back as punctuation alone ("…"): nothing to translate.
            if not WORDS.search(line["text"]) or self.covered(line["start"], line["end"]):
                self.note(event="skip", **line)
                continue
            self.queue.put(line)

    def translating(self):
        """One call in flight at a time: the lines heard while it was answered go together in the
        next one (the subscription's process answers one call at a time; parallel calls only
        queue behind each other there)."""
        translate_lines = None
        while not self.stopped.is_set():
            batch = [self.queue.get()]
            while not self.queue.empty():
                batch.append(self.queue.get())
            batch = [ln for ln in batch if ln.get("text")]  # an empty one only wakes the thread to stop
            if not batch or self.stopped.is_set():
                continue
            t = time.time()
            try:
                if translate_lines is None:
                    translate_lines = spike_translate().translate_lines
                if self.client is None:
                    from palimpsest.ask.common import client
                    self.client = client(self.args.backend)
                with self.lock:
                    history = list(self.history)
                got, stats = translate_lines(self.client, [(ln["text"], ln["end"] - ln["start"]) for ln in batch],
                                             history, self.glossary, self.args.target, screen=self.screen)
            except Exception as e:
                self.tell("fail", f"translation: {type(e).__name__}: {e}")
                continue
            if not got:
                self.tell("fail", f"translation: {stats.get('error') or 'no answer'}")
                continue
            took = time.time() - t
            for k, (line, ans) in enumerate(zip(batch, got)):
                self.shown_line(line, ans, took, len(batch), k == len(batch) - 1)

    def shown_line(self, line, got, took, batch, last):
        line.update(got, translate_s=round(took, 2), batch=batch)
        if got.get("noise") or not got.get("translation"):
            return self.note(event="noise", **line)
        if self.on_screen(got.get("japanese")):
            self.note(event="on_screen", **line)
            if self.args.learn and self.seed_path:
                self.learn(line)
            return
        show = self.now
        late = show - line["end"]
        with self.lock:
            self.history = (self.history + [{"japanese": got["japanese"], "translation": got["translation"],
                                             "speaker": got.get("speaker", "")}])[-8:]
            # Of a batch, only the last line is still worth reading in full; those before it get
            # a moment each, in order, so none is lost.
            stay = max(MIN_SHOW, line["end"] - line["start"]) if last else 0.8
            at = max([show] + [h for s, h, _, src in self.plan if src == "live"])
            self.plan.append((at, at + stay, got["translation"], "live"))
        self.note(event="live", late=round(at - line["end"], 2), **line)
        if late > SLOW:
            self.tell("slow", f"subtitle {late:.1f} s after its line")
        if self.args.learn and self.seed_path:
            self.learn(line)

    def learn(self, line):
        a = int((line["start"] - voiceseed.LEAD) * voiceseed.RATE) - self.kept_base
        if a < 0:
            return self.note(event="learn_skipped", why="sound before the line no longer kept", start=line["start"])
        x = self.kept[a:]
        new = voiceseed.pack(voiceseed.print_of(x, voiceseed.LEAD))
        known = self.known_line(line)
        if known is not None:  # said before, around another sound: one more print of it
            with self.lock:
                known["prints"] = (known.get("prints", []) + [new])[-MOST_PRINTS:]
                known["seen"] = known.get("seen", 1) + 1
                # known in another language only: this one's translation kept too, or the line
                # would never come from the seed in it
                known.setdefault("translations", {}).setdefault(self.args.target, line["translation"])
                self.save_seed()
            return self.note(event="learnt_again", id=known["id"])
        entry = {"id": len(self.seed["lines"]), "duration": round(line["end"] - line["start"], 2),
                 "heard": line["text"], "japanese": line["japanese"], "speaker": line.get("speaker", ""),
                 "translations": {self.args.target: line["translation"]}, "model": "live", "seen": 1,
                 "at": line["start"], "print": new}
        with self.lock:
            self.seed["lines"].append(entry)
            self.save_seed()
        self.note(event="learnt", id=entry["id"])

    def known_line(self, line):
        """The seed's line this one is (the same words restored, about as long), or None."""
        words = lambda t: re.sub(r"[\W_]+", "", t or "")
        said, length = words(line.get("japanese")), line["end"] - line["start"]
        if not said:
            return None
        for ln in self.seed["lines"]:
            if words(ln.get("japanese")) == said and abs(ln["duration"] - length) <= 0.3 * max(length, 0.5):
                return ln
        return None

    def save_seed(self):
        """The seed written (the lock held), and found again from now on, in this play too."""
        self.seed_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.seed_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.seed, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.seed_path)
        self.matcher, self.match_end = voiceseed.Matcher(self.seed["lines"]), None

    # --- the overlay ------------------------------------------------------------------------

    def draw(self):
        with self.lock:
            self.plan = [p for p in self.plan if p[1] > self.now]
            live = [p for p in self.plan if p[0] <= self.now]
        now = max(live, key=lambda p: p[0]) if live else None
        key = now and (now[0], now[2])
        # A subtitle shown is placed again every PLACE seconds: a window of the game's text may
        # have come where it is (`avoid`, the server's).
        if key == self.shown and (now is None or time.time() - self.placed_at < PLACE):
            return
        if now is None:
            self.overlay.hide()
            self.shown, self.where = None, None
            return
        w, h = self.frame_size()
        avoid = self.args.avoid(w, h) if getattr(self.args, "avoid", None) else ()
        rgba, boxes = subtitle(w, h, now[2], self.face, avoid=avoid)
        self.placed_at = time.time()
        if key != self.shown or boxes != self.where:
            self.overlay.show(rgba, boxes=boxes, sigma=3.0)
        self.shown, self.where = key, boxes

    def frame_size(self):
        """The game's frame size, from the frames ring's newest slot."""
        import mmap
        import struct
        path = self.args.frames
        with open(path, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        ring, slot = struct.unpack_from("<II", m, 8)
        best = max(range(ring), key=lambda k: struct.unpack_from("<Q", m, 16 + k * slot)[0])
        w, h = struct.unpack_from("<II", m, 16 + best * slot + 8)
        m.close()
        return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", help="the voice server's URL; none: the seed only")
    ap.add_argument("--target", default="fr")
    ap.add_argument("--glossary")
    ap.add_argument("--seed")
    ap.add_argument("--learn", action="store_true")
    ap.add_argument("--backend", default="claude-code")
    ap.add_argument("--log")
    ap.add_argument("--audio", help="the audio ring (default as the core's)")
    ap.add_argument("--frames", default="/tmp/palimpsest-frames")
    ap.add_argument("--overlay")
    ap.add_argument("--font", nargs="+", required=True)
    Live(ap.parse_args()).run()


if __name__ == "__main__":
    main()
