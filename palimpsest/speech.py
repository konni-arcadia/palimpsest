# SPDX-License-Identifier: AGPL-3.0-only
"""The spoken translation: what is said, in whose voice and tone, and the voice the
wrapper core plays in the game's own sound.

Off by default (the settings' `speech`). When on:

1. **What is spoken** (`utterances`). Dialogue and narration are; menus, panels (item and
   status names), captions, name plates, numbers and the interface are not. The window's role
   from the game's layout decides first (templates.py: dialogue, caption, menu, panel, text);
   the translator's `say` (speech, narration, none) decides a block the layout does not know;
   with neither (the local tier), a block is spoken when it reads as a sentence.
2. **Once.** A text already spoken is not spoken again: lines added to a box, a box scrolling a
   line at a time and scrolling text (a prologue) speak only what is new, a whole
   sentence at a time (`Passage`): a sentence cut by the screen's edge waits for its end.
3. **Cut.** A new text on screen cuts the voice; so does the player taking the translation away.
   The core stops a voice by itself when the overlay it was spoken for leaves the screen (the
   game moved on), with no word from the server.
4. **Voices** (`Cast`). One per speaker, from the speaker's name plate (the translator's
   `speaker`, resolved to the sheet's character so a plate's spellings share one voice), and the
   narrator's otherwise. Chosen once and kept in the seed's game.json, so a character keeps their
   voice across sessions; the owner's choice (`by: owner`) is never changed:

       "voices": {"<engine>/<lang>": {"narrator": {"voice", "by"},
                                       "characters": {"<Japanese name>": {"voice", "by", "name"}}}}

5. **Tone.** The translator gives each block a `tone` in the same call (one word, at no extra
   call); the TTS service maps it to what its engine can do.

The audio goes to the core through `<overlay>-voice` (core/voice.h): a header and
int16 mono samples, streamed as the TTS service makes them, so the voice starts with the first
chunk. Every failure shows on the in-game indicator (ERR_VOICE) and in the log.
"""

import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib

SAYS = ("speech", "narration", "none")
TONES = ("neutral", "happy", "sad", "angry", "shout", "whisper", "hesitant", "scared", "surprised")
QUIET = {"menu", "panel", "caption"}  # window roles never spoken
SPOKEN = {"dialogue"}                 # window roles always spoken (when there is text)
GAP = 0.35                            # seconds of silence between two utterances of one screen
TIMEOUT = 8.0                         # seconds the TTS service has to start answering
ERROR_REPEAT = 10.0                   # an error repeating is told again this often
VOICE_MAGIC = b"PLMPVOX1"
VOICE_HEADER = struct.Struct("<8sIIIIffI")  # magic, id, rate, frames, flags, gain, duck, reserved
TIED, STREAMING = 1, 2

# Told the translator when speech is on, after the system prompt's rules.
PROMPT = """

Spoken aloud: the player hears the translation. For each block set "say": "speech" (a character
speaking), "narration" (prose telling the story, a narrator, a sign read aloud), or "none" (menus,
item, place and character names standing alone, numbers, labels, buttons, the interface, a name
plate, a block with no translation). And set "tone", how the line is said, one of: neutral, happy,
sad, angry, shout, whisper, hesitant, scared, surprised."""

ITEM = {"say": {"type": "string", "enum": list(SAYS)}, "tone": {"type": "string", "enum": list(TONES)}}


def schema(form):
    """The answer's form with `say` and `tone` on each block (Pipeline.schema, speech on)."""
    blocks = form["properties"]["blocks"]
    item = blocks["items"]
    item = {**item, "properties": {**item["properties"], **ITEM}, "required": item["required"] + list(ITEM)}
    return {**form, "properties": {**form["properties"], "blocks": {**blocks, "items": item}}}


# -- what is said -------------------------------------------------------------------------------

MARKS = re.compile(r"⟦\d+\|(.*?)⟧")
LEADING = re.compile(r"^[\s◆◇♦▶▷►▸●○■□★☆♪→⇒☞▼▽◎*・]+")
CURSOR = re.compile(r"[▼▽▶►]+\s*$")
HEAD = re.compile(r"^([^\s«“\"「:：]{1,20}(?: [^\s«“\"「:：]{1,20}){0,2})\s*(?:[:：]|(?=[«“\"「]))\s*")
QUOTED = re.compile(r"^[«“\"「]\s*(.*?)\s*[»”\"」]?$", re.S)
END = re.compile(r"[.!?…。！？](?:[\s»”\"」)]*)")
LETTER = re.compile(r"[^\W\d_]", re.U)


def clean(lines, speaker_name=""):
    """The text to speak from a block's translation lines: one string, the colour marks, line
    marks, cursors and a speaker's name heading the text (`Nina: …`, `Nina « … »`) taken off."""
    out = []
    for line in lines:
        line = CURSOR.sub("", LEADING.sub("", MARKS.sub(r"\1", line or ""))).strip()
        if not line:
            continue
        if out and out[-1].endswith("-") and line[:1].islower():
            out[-1] = out[-1][:-1] + line  # a word broken over two lines
        else:
            out.append(line)
    text = re.sub(r"\s+", " ", " ".join(out)).strip()
    head = HEAD.match(text)
    if head and len(text) > head.end() and (not speaker_name or head.group(1).strip().lower() == speaker_name.lower()
                                            or text[head.end() - 1:head.end()] in "«“\"「"):
        if speaker_name or len(head.group(1).split()) <= 2 and text[head.end():head.end() + 1] in "«“\"「" \
                or head.group(0).rstrip().endswith((":", "：")):
            text = text[head.end():]
    q = QUOTED.match(text)
    if q:
        text = q.group(1)
    return text.strip()


def sentence_like(text):
    """Whether a text with no layout and no word from the translator reads as something said:
    three words or more with letters and a sentence's end (not a figure, a name, a label, a
    place and a date on a card)."""
    words = [w for w in text.split() if LETTER.search(w)]
    return len(words) >= 3 and bool(END.search(text))


def utterances(blocks):
    """What to say of a screen, in order: [{"text", "speaker", "say", "tone", "window", "key"}].
    `blocks`: the pipeline's trace blocks (trace_blocks), with each block's `kind` and `role` from
    the layout, `say` and `tone` from the translator, when known."""
    plates, out = {}, []
    for b in blocks:
        if b.get("role") == "tag" and b.get("translation_lines"):
            plates[b.get("window")] = (b.get("japanese") or "", clean(b["translation_lines"]))
    for b in blocks:
        if b.get("dropped") or b.get("keep") or b.get("cells") or b.get("role") == "tag":
            continue
        lines = b.get("translation_lines") or []
        kind, say = b.get("kind"), b.get("say")
        if not lines or kind in QUIET or say == "none":
            continue
        plate = plates.get(b.get("window")) if b.get("window") else None
        speaker = b.get("speaker") or (plate[0] if plate else "")
        first = (lines[0] or "").strip() if lines else ""
        if speaker and len(lines) > 1 and not END.search(first) and (
                letters(first) == letters(speaker) or len(first.split()) == 1 and first[:1].isupper()):
            lines = lines[1:]  # the plate drawn as the box's first line (Kaelin / ...)
        text = clean(lines, plate[1] if plate else "")
        if not text or not LETTER.search(text):
            continue
        if kind not in SPOKEN and say not in ("speech", "narration") and not sentence_like(text):
            continue
        tone = b.get("tone") if b.get("tone") in TONES else "neutral"
        out.append({"text": text, "speaker": speaker, "say": say or ("speech" if speaker else "narration"),
                    "tone": tone, "window": b.get("window") or "", "key": b.get("key")})
    return out


def sentences(text):
    """(whole sentences, the rest): the text cut after its last sentence end."""
    ends = [m.end() for m in END.finditer(text)]
    if not ends:
        return "", text
    return text[:ends[-1]].strip(), text[ends[-1]:].strip()


def letters(text):
    return "".join(c for c in text.lower() if c.isalnum())


def split(text):
    """The text's sentences (the last one maybe unfinished)."""
    out, at = [], 0
    for m in END.finditer(text):
        out.append(text[at:m.end()].strip())
        at = m.end()
    return [x for x in out + [text[at:].strip()] if x]


def continuation(before, now):
    """What `now` says after `before`, when it begins with it (letters and figures alone compared:
    a comma that became a full stop as lines were added does not count): "" when nothing new,
    None when `now` does not go on from `before`."""
    want = letters(before)
    if not want or not letters(now).startswith(want):
        return None
    n = 0
    for i, c in enumerate(now):
        if c.lower().isalnum():
            n += len(c.lower())
            if n >= len(want):
                rest = now[i + 1:]
                return rest.lstrip(" ,.;:!?…»”\"").strip() if letters(rest) else ""
    return ""


class Passage:
    """Scrolling text spoken a whole sentence at a time, each line once: lines come in by their
    number (memory.Lines) as they scroll in; a sentence still running past the screen's edge waits
    for the line that ends it, or for the passage's end (`flush`)."""

    def __init__(self):
        self.seen, self.rest = set(), ""

    def feed(self, lines):
        """`lines`: {number: text} of the lines on screen. Returns the sentences now whole."""
        new = [n for n in sorted(lines) if n not in self.seen and lines[n]]
        if not new:
            return ""
        self.seen |= set(new)
        text = " ".join([self.rest] + [clean([lines[n]]) for n in new]).strip()
        done, self.rest = sentences(text)
        return done

    def flush(self):
        text, self.rest = self.rest, ""
        return text


# -- voices -------------------------------------------------------------------------------------

def stable(name):
    return zlib.crc32(name.encode("utf-8"))


FEMALE = re.compile(r"\b(woman|girl|female|lady|mother|queen|princess|sister|grandmother|femme|fille|dame)\b", re.I)
MALE = re.compile(r"\b(man|boy|male|gentleman|father|king|prince|brother|grandfather|homme|garçon)\b", re.I)


def gender(sound):
    """female, male or "" from a character's `sound` in the sheet (story.py)."""
    sound = sound or ""
    return "female" if FEMALE.search(sound) else "male" if MALE.search(sound) else ""


class Cast:
    """The voices of one game for one engine and language, kept in the seed's game.json."""

    def __init__(self, seed, engine, lang, pool, narrator=None):
        """`pool`: the service's voices for the language ([{"id", "gender", ...}]), in the order
        they are handed out; `narrator`: the narrator's voice by default (else the pool's first)."""
        self.seed, self.at = seed, f"{engine}/{lang}"
        self.pool = [v["id"] for v in pool]
        self.genders = {v["id"]: v.get("gender") or "" for v in pool}
        self.default_narrator = narrator if narrator in self.pool else (self.pool[0] if self.pool else None)
        data = seed.read() if seed is not None else {}
        stored = (data.get("voices") or {}).get(self.at) or {}
        # The glossary's names: a plate in kana, the name in kanji and the translated name the
        # translator may give as the speaker are one character.
        self.names = {k: v.get("translation") for k, v in ((data.get("glossary") or {}).get(lang) or {}).items()
                      if isinstance(v, dict) and v.get("translation")}
        self.narrator = (stored.get("narrator") or {}).get("voice") or self.default_narrator
        self.characters = {k: dict(v) for k, v in (stored.get("characters") or {}).items()}
        self.lock = threading.Lock()

    def voice(self, speaker, story=None, name=""):
        """The voice of `speaker` (a Japanese name or plate), chosen and kept on first use; the
        narrator's for no speaker."""
        if not speaker or not self.pool:
            return self.narrator
        who = self.who(speaker, story)
        with self.lock:
            if who in self.characters and self.characters[who].get("voice") in self.pool:
                return self.characters[who]["voice"]
            used = [c["voice"] for c in self.characters.values()] + [self.narrator]
            free = [v for v in self.pool if v not in used] or [v for v in self.pool if v != self.narrator] or self.pool
            # The sheet's `sound` (a young woman...): a voice of that gender, when the service knows them.
            sheet = ((getattr(story, "sheet", None) or {}).get("characters") or {}).get(who) or {}
            g = gender(sheet.get("sound"))
            free = [v for v in free if self.genders.get(v) == g] or free if g else free
            pick = free[stable(who) % len(free)]  # the same name gets the same voice on another machine
            self.characters[who] = {"voice": pick, "by": "auto", **({"name": name} if name else {})}
            self.save()
            return pick

    def who(self, speaker, story=None):
        """The one name a speaker's plates and spellings share: the sheet's character, else the
        glossary's translated name ("Kaelin", ホシノ and 星野竜一 are Kaelin Ward)."""
        if story is not None and story.who(speaker):
            return story.who(speaker)
        if speaker in self.names:
            return self.names[speaker]
        low = speaker.lower()
        for name in self.names.values():
            if low in (name.lower(), name.split(" ")[0].lower()):
                return name
        return speaker

    def save(self):
        if self.seed is None:
            return
        at, narrator, characters = self.at, self.narrator, {k: dict(v) for k, v in self.characters.items()}

        def change(d):
            v = d.setdefault("voices", {}).setdefault(at, {})
            if (v.get("narrator") or {}).get("by") != "owner":
                v["narrator"] = {"voice": narrator, "by": "auto"}
            kept = v.setdefault("characters", {})
            for k, c in characters.items():
                if (kept.get(k) or {}).get("by") != "owner":
                    kept[k] = c
        self.seed.update(change)


# -- the voice file the core plays ----------------------------------------------------------------

class VoiceFile:
    """`<overlay>-voice` (core/voice.h): a new id per text, samples streamed in."""

    def __init__(self, path):
        self.path = path
        self.id = int(time.time()) & 0xFFFF
        self.lock = threading.Lock()
        self.frames, self.rate, self.started = 0, 0, 0.0

    def _header(self, flags):
        return VOICE_HEADER.pack(VOICE_MAGIC, self.id, self.rate, self.frames, flags, 1.0, 0.35, 0)

    def start(self, rate, pcm=b"", streaming=True):
        """A new voice (cutting the one playing), its first samples."""
        with self.lock:
            self.id = (self.id + 1) & 0xFFFFFFFF or 1
            self.rate, self.frames, self.started = rate, len(pcm) // 2, time.monotonic()
            tmp = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                f.write(self._header(TIED | (STREAMING if streaming else 0)) + pcm)
            for _ in range(20):  # on Windows the core may hold the file for a moment
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    time.sleep(0.005)
            return self.id

    def append(self, voice_id, pcm, streaming=True):
        """More samples of voice `voice_id`, if it is still the newest: samples first, then the
        header that counts them."""
        with self.lock:
            if voice_id != self.id:
                return False
            with open(self.path, "r+b") as f:
                f.seek(VOICE_HEADER.size + 2 * self.frames)
                f.write(pcm)
                self.frames += len(pcm) // 2
                f.seek(0)
                f.write(self._header(TIED | (STREAMING if streaming else 0)))
            return True

    def playing(self):
        """Whether the voice written last should still be playing (by the clock)."""
        return self.rate and time.monotonic() < self.started + self.frames / self.rate + 0.2

    def cut(self):
        self.start(self.rate or 24000, b"", streaming=False)


# -- the whole -----------------------------------------------------------------------------------

class Speech:
    """Speaks what a screen shows through the TTS service at `url` into the core's voice file.
    `tell(event)`: the indicator; `log(text)`: the server's log."""

    def __init__(self, url, overlay_path, tell, log=print, lang="fr"):
        self.url = url.rstrip("/")
        self.file = VoiceFile(overlay_path + "-voice")
        self.tell, self.log, self.lang = tell, log, lang
        self.casts = {}
        self.engine, self.voices = None, None
        self.passage = None
        self.passage_of = None  # the session's passage (memory.Lines' number) the Passage is of
        self.said = {}       # window -> the text spoken last in it (lines added speak the rest)
        self.request = 0     # the newest screen spoken: older work stops
        self.error_at = 0.0
        self.timings = []    # (chars, seconds to the first audio, seconds of audio, seconds to make it)

    # -- the service --
    def fail(self, why):
        self.log(f"speech: {why}")
        now = time.monotonic()
        if now - self.error_at >= ERROR_REPEAT:
            self.error_at = now
            from palimpsest.overlay import ERR_VOICE
            self.tell(ERR_VOICE)

    def service(self):
        """(engine name, voices) of the service, asked once; None when it cannot be reached."""
        if self.voices is None:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=3) as r:
                    self.engine = json.load(r).get("engine")
                with urllib.request.urlopen(self.url + "/voices", timeout=3) as r:
                    self.voices = json.load(r)
            except (OSError, ValueError) as e:
                self.fail(f"TTS service unreachable at {self.url} ({e})")
                return None
        return self.engine, self.voices

    def cast(self, seed):
        got = self.service()
        if got is None:
            return None
        engine, voices = got
        key = (id(seed), engine, self.lang)
        if key not in self.casts:
            pool = [v for v in voices if v.get("lang") == self.lang]
            narrator = next((v["id"] for v in pool if "fabien" in v["id"] or v["id"] == "ff_siwis"), None)
            self.casts[key] = Cast(seed, engine, self.lang, pool, narrator)
        return self.casts[key]

    # -- what the server calls --
    def plan(self, blocks, revise=False):
        """(what to say, whether it goes on from the voice playing) for a translation shown. A
        text that only grew (lines added, `revise`, or the same box's text going on) speaks what
        is new and does not cut the voice; another text cuts it."""
        said = utterances(blocks)
        todo, grew = [], False
        for u in said:
            place = u["window"] or "speaker:" + u["speaker"]
            before = self.said.get(place)
            rest = continuation(before, u["text"]) if before else None
            if rest is not None:
                grew = True
                if rest:
                    todo.append(dict(u, text=rest))
            elif revise and before:
                # Lines added and the whole box translated again, worded anew: the sentences not
                # heard yet.
                heard = {letters(x) for x in split(before)}
                new = " ".join(x for x in split(u["text"]) if letters(x) not in heard)
                grew = True
                if new:
                    todo.append(dict(u, text=new))
            else:
                todo.append(u)
            self.said[place] = u["text"]
        if not grew:  # another text: what was said in other places is over
            self.said = {(u["window"] or "speaker:" + u["speaker"]): u["text"] for u in said}
        return todo, grew or revise

    def screen(self, blocks, seed=None, story=None, revise=False):
        """A translation shown: its dialogue and narration spoken (`plan`)."""
        todo, go_on = self.plan(blocks, revise)
        self.speak(todo, seed, story, go_on=go_on)

    def scroll(self, lines, seed=None, story=None, new=False):
        """Scrolling text on screen: {line number: translated text}; `new`: another passage."""
        if new or self.passage is None:
            self.passage = Passage()
        text = self.passage.feed(lines)
        if text:
            self.speak([{"text": text, "speaker": "", "say": "narration", "tone": "neutral"}], seed, story,
                       go_on=not new)

    def passage_end(self, seed=None, story=None):
        if self.passage is not None:
            text = self.passage.flush()
            self.passage = None
            if text:
                self.speak([{"text": text, "speaker": "", "say": "narration", "tone": "neutral"}], seed, story,
                           go_on=True)

    def retarget(self, lang):
        """Another destination language: its own voices."""
        self.cut()
        self.lang = lang

    def cut(self):
        """The player took the translation away: silence at once."""
        self.request += 1
        self.said.clear()
        self.file.cut()

    def speak(self, todo, seed, story, go_on=False):
        self.request += 1
        me = self.request
        if not go_on:
            self.file.cut()
        if not todo:
            return
        threading.Thread(target=self._speak, args=(me, todo, seed, story, go_on), daemon=True).start()

    def _speak(self, me, todo, seed, story, go_on):
        cast = self.cast(seed)
        if cast is None:
            return
        voice_id = self.file.id if go_on and self.file.playing() else None
        for n, u in enumerate(todo):
            if self.request != me:
                return
            # Someone speaking with no plate (a voice off screen): a voice of their own, not the narrator's.
            voice = cast.voice(u["speaker"] or ("?" if u.get("say") == "speech" else ""), story)
            t0 = time.monotonic()
            body = json.dumps({"text": u["text"], "voice": voice, "tone": u["tone"], "lang": self.lang}).encode()
            req = urllib.request.Request(self.url + "/speak", data=body, headers={"Content-Type": "application/json"})
            first, frames = None, 0
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                    rate = int(r.headers.get("X-Rate") or 24000)
                    gap = b"\0\0" * int(GAP * rate) if voice_id is not None else b""
                    while self.request == me:
                        pcm = r.read1(8192) if hasattr(r, "read1") else r.read(8192)
                        if not pcm:
                            break
                        pcm = pcm[: len(pcm) // 2 * 2]
                        if first is None:
                            first = time.monotonic() - t0
                        if voice_id is None:
                            voice_id = self.file.start(rate, pcm)
                        else:
                            if not self.file.append(voice_id, gap + pcm):
                                return  # another voice took the file: this one is cut
                            gap = b""
                        frames += len(pcm) // 2
            except urllib.error.HTTPError as e:
                if e.code != 409:  # 409: a newer line took the service, as it should
                    self.fail(f"TTS service answered {e.code}: {e.read()[:200]!r}")
                return
            except (OSError, ValueError) as e:
                self.fail(f"TTS service failed ({e})")
                self.voices = None  # asked again next time: it may have come back
                return
            if first is None:
                continue
            took = time.monotonic() - t0
            self.timings.append((len(u["text"]), round(first, 2), round(frames / rate, 2), round(took, 2)))
            self.log(f"speech: {len(u['text'])} chars as {voice} ({u['tone']}): first audio {first:.2f}s, "
                     f"{frames / rate:.1f}s in {took:.1f}s")
        if voice_id is not None and self.request == me:
            self.file.append(voice_id, b"", streaming=False)  # the stream ended: the core may finish
