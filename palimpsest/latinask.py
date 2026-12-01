# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 5's question about Latin letters: Sonnet shown the screen and the runs
of Latin letters or figures the readers found on it, asked what each one is: a word (translated),
a name or a code (kept), not text, or kana the readers took for Latin letters.

Asked inside the screen's document question (regions_taught.MARKUP_LATIN) it was answered on 38
stills of 275 and made Sonnet keep more Japanese; asked about one piece at a time (the measure's
subagents) it agreed with the owner on 42 of 43. This is the second way, one call per screen for
all its runs, the screen enlarged as for the document.

`Asker(...)(frame, runs)` -> one answer per run (LATIN_ANSWERS of docgroup, or None). Every call
goes through answerkeep, kept by frame, model and the question (which names the runs, as read):
asking twice costs nothing, the budget holds, and `replay=True` (the bench) never calls. Not
plugged into play: it is a call of its own, about two seconds, on the screen's path
(docgroup.LATIN_ASK stays None there).
"""

import json
import time

from palimpsest import answerkeep

MODEL = "claude-sonnet-5-5"
ANSWERS = ("word", "name", "code", "not_text", "japanese")
MAX_TOKENS = 1500
INPUT_MOST = 4000         # input tokens counted at most for a call's dearest cost (an image is ~1,500)
BUDGET = 1.0              # US dollars a session may spend on it

QUESTION = """This is a screen of a Japanese video game, enlarged {k}x with nearest-neighbour: the image is {w}x{h} pixels.
A text reader found these runs of Latin letters or figures on it (each rect is "x0 y0 x1 y1" in pixels of this image, then what the reader read, which may be misread):
{runs}
Look at each place on the screen and say what is drawn there, one of:
- word: a word or phrase of the game, to translate (START, NEW GAME, SCORE, Save, Continue)
- name: a proper name, to leave as drawn (a character, a place, a brand, a console, a title drawn as a logo, a copyright line)
- code: a figure, a stat, an abbreviation or a code, to leave as drawn (120, HP, LV, ATK, 3/9, A-1)
- not_text: not writing at all (a sprite, a pattern, a wall, an icon)
- japanese: kana or kanji that the reader took for Latin letters or figures
Answer with one answer per run, by its number."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"],
          "properties": {"answers": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["n", "answer"],
              "properties": {"n": {"type": "integer"}, "answer": {"type": "string", "enum": list(ANSWERS)}}}}}}


def scale_for(width, height, longest=1100):
    return max(1, min(3, longest // max(width, height)))


def question(frame, runs):
    """(the question as kept: its text, the schema, the effort; the enlargement). `runs`:
    [{"rect": [x0, y0, x1, y1] in the frame's pixels, "text": what was read}]."""
    h, w = frame.shape[:2]
    k = scale_for(w, h)
    listed = "\n".join(f'{n + 1}. rect "{" ".join(str(int(round(v * k))) for v in r["rect"])}", read {json.dumps(r["text"], ensure_ascii=False)}'
                       for n, r in enumerate(runs))
    return {"task": "latin-runs", "variant": "v1", "text": QUESTION.format(k=k, w=w * k, h=h * k, runs=listed),
            "schema": SCHEMA, "effort": "low", "max_tokens": MAX_TOKENS}, k


def answers_of(answer, n):
    """The model's answer as one answer (or None) per run."""
    out = [None] * n
    for a in (answer or {}).get("answers") or []:
        if isinstance(a, dict) and isinstance(a.get("n"), int) and 1 <= a["n"] <= n and a.get("answer") in ANSWERS:
            out[a["n"] - 1] = a["answer"]
    return out


class Asker:
    def __init__(self, keep=None, model=MODEL, replay=False, budget=BUDGET, client=None, on_error=None):
        self.model, self.on_error = model, on_error
        self.keep = keep or answerkeep.Keep(budget=budget, replay=replay)
        if replay:
            self.keep.replay = True
        self.client = client
        if self.client is None and not self.keep.replay:
            from palimpsest import regions_taught
            if not regions_taught.load_key():
                raise RuntimeError("the Latin question needs an API key (ANTHROPIC_API_KEY in .env)")
            import anthropic
            self.client = anthropic.Anthropic()
        self.stats = {"asked": 0, "kept": 0, "missing": 0, "failed": 0}

    def __call__(self, frame, runs):
        if not runs:
            return []
        prompt, k = question(frame, runs)
        rec = self.keep.kept(frame, self.model, prompt)
        if rec is not None:
            self.stats["kept"] += 1
            return answers_of(rec["answer"], len(runs))
        if self.keep.replay:
            self.stats["missing"] += 1
            return [None] * len(runs)
        try:
            got = self.keep.ask(frame, self.model, prompt, self.caller(frame, prompt, k),
                                most=self.keep.dearest(self.model, INPUT_MOST, MAX_TOKENS))
        except Exception as e:  # noqa: BLE001  (told, and stage 5 goes on without the answer)
            self.stats["failed"] += 1
            if self.on_error is not None:
                self.on_error(e)
            return [None] * len(runs)
        self.stats["asked"] += 1
        return answers_of(got, len(runs))

    def caller(self, frame, prompt, k):
        def call():
            from palimpsest import regions_taught
            content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": regions_taught.image_png(frame, k)}},
                       {"type": "text", "text": prompt["text"]}]
            t = time.time()
            r = self.client.messages.create(model=self.model, max_tokens=prompt["max_tokens"],
                                            messages=[{"role": "user", "content": content}],
                                            output_config={"effort": prompt["effort"],
                                                           "format": {"type": "json_schema", "schema": prompt["schema"]}})
            usage = r.usage.to_dict() if hasattr(r.usage, "to_dict") else dict(r.usage)
            text = next((b.text for b in r.content if b.type == "text"), "")
            try:
                got = json.loads(text)
            except json.JSONDecodeError:
                got = {"answers": [], "unparsed": text[:2000]}
            got["seconds"] = round(time.time() - t, 2)
            return got, usage
        return call
