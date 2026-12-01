# SPDX-License-Identifier: AGPL-3.0-only
"""A cutscene's spoken lines kept in the game's seed, and found again by their sound.

Each line is kept once, with what the player needs to see it again with no wait:

    {"id", "duration", "heard", "japanese", "speaker", "translations": {"fr": ...},
     "model", "seen", "print": "<base64 of int32 pairs (hash, frame)>", "prints": [...]}

`prints`, when there: the same line's prints from other plays (another pace, another sound
around it), found by any of them.

`print` is an audio fingerprint of the sound around the line's start: from LEAD seconds
before it (the music, the effect, the previous line that lead to it) to HEAD seconds into it.
The hashes are pairs of spectral peaks (frequency of each, time between them), the frame
counted from the line's start (FRAME seconds each), as in landmark fingerprinting: they survive
a change of volume, some noise and a shift in time, and a stretch of sound is found by the votes
of its hashes for one line at one start.

In play, Matcher hears the game's sound as it comes, and when enough hashes agree on a line and
a start, gives that start: the subtitle is shown then, from the seed, with no recognition and
no translation. With LEAD before the line, the start is known before the line is said (when the
sound before it is not silence); with silence before, from HEAD into it at the latest.

    python voiceseed.py build <audio.wav> <lines.json> <voice.json>   # a seed from a recording
                                                                      # (translate.py's or asr.py's lines)
    python voiceseed.py find <audio.wav> <voice.json>                 # lines found in a recording
"""

import base64
import json
import sys
import wave

import cv2
import numpy as np

RATE = 11025        # the sound taken down to this rate (a quarter of 44.1 kHz) for the prints
FFT, HOP = 1024, 256
FRAME = HOP / RATE  # 23 ms
LEAD, HEAD = 2.0, 0.6
PEAKS = 3           # peaks kept per frame
FAN = 4             # pairs made from each peak
REACH = 32          # frames a pair may span
VOTES = 20          # hashes that must agree on a line and a start
SHARE = 0.2         # and at least this share of the line's print
REPEATS = 3         # a hash more often than this in one print is left out of the index
SHARED = 3          # and one in more lines than this
SLACK = 1           # frames on each side whose votes count with a start's
# What finds a line. "voice": its own sound, from its start (HEAD seconds): HEAD_SHARE of its
# hashes there agree, whatever came before it. "lead": SHARE of all its hashes, the sound before
# it (LEAD seconds) included, so it can show before it is said; but a player's pace changes that
# sound in a dialogue (8 of 36 lines found again), and music or an effect heard again without the
# line found it alone: subtitles while nobody spoke.
MODE = "voice"
HEAD_SHARE = 0.1
HEAD_VOTES = 10


def down(samples, rate):
    """int16 or float (n,) or (n, 2) at `rate` to float32 mono at RATE (an integer factor of it,
    averaged: enough for peaks below 5 kHz)."""
    x = np.asarray(samples, np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    k = int(round(rate / RATE))
    x = x[:len(x) // k * k].reshape(-1, k).mean(1)
    return x / 32768 if np.abs(x).max(initial=0) > 2 else x


def peaks(x):
    """[(frame, bin)] of the strongest local maxima of the spectrogram."""
    if len(x) < FFT:
        return []
    n = 1 + (len(x) - FFT) // HOP
    idx = np.arange(FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(FFT), axis=1))[:, 8:400]  # ~90 Hz to 4.3 kHz
    db = 20 * np.log10(spec + 1e-6).astype(np.float32)
    local = cv2.dilate(db, np.ones((7, 15), np.uint8)) == db
    loud = (db > db.mean(1, keepdims=True) + 6) & (db > -70)
    out = []
    for t in range(n):
        f = np.nonzero(local[t] & loud[t])[0]
        if len(f):
            f = f[np.argsort(-db[t, f])[:PEAKS]]
            out += [(t, int(b)) for b in f]
    return out


def hashes(x):
    """[(hash, frame)] of pairs of peaks."""
    p = peaks(x)
    out = []
    for i, (t1, f1) in enumerate(p):
        made = 0
        for t2, f2 in p[i + 1:]:
            dt = t2 - t1
            if dt == 0:
                continue
            if dt > REACH or made >= FAN:
                break
            out.append(((f1 << 15) | (f2 << 6) | dt, t1))
            made += 1
    return out


def pack(pairs):
    return base64.b64encode(np.asarray(pairs, "<i4").reshape(-1).tobytes()).decode()


def unpack(text):
    return np.frombuffer(base64.b64decode(text), "<i4").reshape(-1, 2)


def print_of(x, start):
    """The print of the line starting at `start` seconds of x (mono at RATE): its hashes with
    frames counted from the start."""
    a = max(0, int((start - LEAD) * RATE)) // HOP * HOP  # on the stream's grid of frames, as Matcher's
    b = int((start + HEAD) * RATE)
    off = int(round((start - a / RATE) / FRAME))
    return [(h, t - off) for h, t in hashes(x[a:b])]


class Matcher:
    """Hears the sound as it comes (feed) and gives the seed's lines whose start it finds."""

    def __init__(self, lines):
        self.lines = lines
        self.index = {}
        for i, ln in enumerate(lines):
            # A line heard again in another context (a player's pace) keeps that print too.
            pairs = np.concatenate([unpack(p) for p in [ln["print"]] + ln.get("prints", [])])
            hs, counts = np.unique(pairs[:, 0], return_counts=True)
            often = set(hs[counts > REPEATS].tolist())  # a held note: the same pair frame after frame
            for h, t in pairs:
                if int(h) not in often:
                    self.index.setdefault(int(h), []).append((i, int(t)))
        common = {h for h, v in self.index.items() if len({i for i, _ in v}) > SHARED}
        for h in common:  # music under many lines tells none of them apart
            del self.index[h]
        self.sizes = [sum(1 for v in self.index.values() for i, _ in v if i == k) for k in range(len(lines))]
        # One print's own sound (several prints of a line are each a whole: one must agree).
        self.heads = [int((unpack(ln["print"])[:, 1] >= 0).sum()) for ln in lines]
        self.buf = np.zeros(0, np.float32)
        self.base = 0          # sample index (at RATE) of buf[0]
        self.found = []        # (line, start frame) already given

    def feed(self, x):
        """x: the next samples, mono at RATE. Returns [(line index, start in seconds of the
        stream)] found in them."""
        self.buf = np.concatenate([self.buf, x])
        keep = int((LEAD + HEAD + 1.0) * RATE)
        if len(self.buf) > keep:
            cut = len(self.buf) - keep
            cut -= cut % HOP  # keep the frames where they were
            self.buf, self.base = self.buf[cut:], self.base + cut
        votes, head = {}, {}
        frame0 = self.base // HOP
        for h, t in set(hashes(self.buf)):
            for i, rel in self.index.get(h, ()):
                key = (i, frame0 + t - rel)
                votes[key] = votes.get(key, 0) + 1
                if rel >= 0:
                    head[key] = head.get(key, 0) + 1
        out = []
        for (i, s), _ in votes.items():
            # A start between two frames splits its votes: they are counted with the neighbours'.
            n = sum(votes.get((i, s + d), 0) for d in range(-SLACK, SLACK + 1))
            if n < VOTES or any(votes.get((i, s + d), 0) > votes[(i, s)] for d in range(-SLACK, SLACK + 1) if d):
                continue
            if any(abs(s - f) <= 2 * SLACK for j, f in self.found if j == i):
                continue
            own = sum(head.get((i, s + d), 0) for d in range(-SLACK, SLACK + 1))
            if MODE == "lead" and n < max(VOTES, SHARE * self.sizes[i]):
                continue
            if MODE == "voice" and own < max(HEAD_VOTES, HEAD_SHARE * self.heads[i]):
                continue  # not the line's own voice: the sound before it, heard again, or not yet
            self.found.append((i, s))
            out.append((i, s * FRAME, n))
        return out


def read_wav(path):
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())
        return a, w.getframerate()


def build(audio, lines_path, out):
    a, rate = read_wav(audio)
    x = down(a, rate)
    d = json.load(open(lines_path, encoding="utf-8"))
    if "models" in d:  # asr.py's output: each line as heard (a bench's seed, no translation)
        model = "anime" if "anime" in d["models"] else next(iter(d["models"]))
        d = {"target": "ja", "model": model,
             "lines": [{"start": a, "end": b, "heard": h["text"], "japanese": h["text"], "translation": h["text"],
                        "noise": not any(c.isalnum() for c in h["text"])}
                       for (a, b), h in zip(d["lines"], d["models"][model]["lines"])]}
    kept = []
    for n, ln in enumerate(d["lines"]):
        if ln.get("noise") or not ln.get("translation"):
            continue
        kept.append({"id": n, "duration": round(ln["end"] - ln["start"], 2), "heard": ln["heard"],
                     "japanese": ln["japanese"], "speaker": ln.get("speaker", ""),
                     "translations": {d["target"]: ln["translation"]}, "model": d.get("model"), "seen": 1,
                     "at": round(ln["start"], 2), "print": pack(print_of(x, ln["start"]))})
    json.dump({"version": 1, "rate": RATE, "frame": FRAME, "lead": LEAD, "head": HEAD, "lines": kept},
              open(out, "w", encoding="utf-8"), ensure_ascii=False)
    size = sum(len(k["print"]) for k in kept)
    print(f"{len(kept)} lines, prints {size / 1024:.0f} KB in all, {size / len(kept) / 1024:.1f} KB a line")


def find(audio, seed, step=0.1, noise=0.0, gain=1.0):
    """Feeds a recording to the Matcher as it would come in play; prints what it finds, when."""
    a, rate = read_wav(audio)
    x = down(a, rate) * gain
    if noise:
        x = x + np.random.default_rng(0).normal(0, noise, len(x)).astype(np.float32)
    lines = json.load(open(seed, encoding="utf-8"))["lines"]
    m = Matcher(lines)
    k = int(step * RATE)
    got = []
    for at in range(0, len(x), k):
        for i, start, n in m.feed(x[at:at + k]):
            heard_at = (at + k) / RATE
            got.append({"line": i, "start": start, "at": lines[i]["at"], "found_at": heard_at, "votes": n})
    return lines, got


def main():
    if sys.argv[1] == "build":
        build(*sys.argv[2:5])
    elif sys.argv[1] == "find":
        noise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        gain = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
        lines, got = find(sys.argv[2], sys.argv[3], noise=noise, gain=gain)
        first = {}
        for g in got:
            first.setdefault(g["line"], g)
        early = [g["start"] - g["found_at"] for g in first.values()]
        # Another play starts the scene at another time: starts are judged against the median shift.
        shift = float(np.median([g["start"] - g["at"] for g in first.values()])) if first else 0.0
        off = [g["start"] - g["at"] - shift for g in first.values()]
        wrong = [g for g in got if abs(g["start"] - g["at"] - shift) > 0.2]
        print(f"{len(first)} of {len(lines)} lines found, {len(got) - len(first)} found again, "
              f"{len(wrong)} at a wrong time (scene shifted {shift:.2f} s); start error max {max(map(abs, off), default=0) * 1000:.0f} ms; "
              f"known before the line starts: {sum(e > 0 for e in early)}, median lead "
              f"{sorted(early)[len(early) // 2] if early else 0:.2f} s")


if __name__ == "__main__":
    main()
