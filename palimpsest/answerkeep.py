# SPDX-License-Identifier: AGPL-3.0-only
"""Kept model answers: what a vision model said about a screen, kept so that it is never paid
for twice.

    keep = Keep(folder, budget=0.50)                     # <data>/kept/answers by default
    answer = keep.ask(frame, "claude-haiku-5-5", prompt, call, most=keep.dearest(model, 1500, 800))

An answer is kept under the frame's content (its pixels and size), the model's name and the
prompt's digest: `<folder>/<model>/<prompt digest>/<frame digest>.json`, with the usage and the
cost beside it. `ask` gives the kept answer when there is one, at no cost; else, unless the keep
replays only (`replay=True`, the bench: an answer not kept raises NotKept, no call), it makes the
call through `call()`, which returns `(answer, usage)` (usage as the API gives it: input_tokens,
output_tokens, cache_creation_input_tokens, cache_read_input_tokens), keeps both, and adds the
cost to the ledger (`<folder>/ledger.json`, every call ever made through a keep in that folder).

**The budget** (US dollars) is the run's: what the calls made through this keep may spend in all
(`spent`). A call is refused (OverBudget, before anything is sent) when what was spent plus the
dearest it can cost (`most`, from `dearest`: its input tokens and its output limit at the
model's prices) would pass it. The prices are those of the first-party API, per million tokens.
"""

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

# US dollars per million tokens (input, output), first-party API, 2026-11.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}


class OverBudget(RuntimeError):
    """A call refused: it could pass the run's budget."""


class NotKept(LookupError):
    """A keep that replays only was asked for an answer it does not have."""


def frame_digest(frame):
    a = np.ascontiguousarray(np.asarray(frame)[:, :, :3])
    return hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()


def prompt_digest(prompt):
    text = prompt if isinstance(prompt, str) else json.dumps(prompt, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cost(model, usage, prices=PRICES):
    pin, pout = prices[model]
    inp = usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
    return (inp * pin + usage.get("output_tokens", 0) * pout) / 1e6


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def default_folder():
    """<data>/kept/answers of the main checkout (data/ is ignored by git)."""
    import subprocess
    here = Path(__file__).resolve().parents[1]
    common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    root = Path(common).parent if common else here
    return root / "data" / "kept" / "answers"


class Keep:
    def __init__(self, folder=None, budget=0.0, replay=False, prices=PRICES):
        self.folder = Path(folder) if folder else default_folder()
        self.budget, self.replay, self.prices = float(budget), replay, prices
        self.spent = 0.0
        self.stats = {"kept": 0, "asked": 0, "refused": 0}
        self.lock = threading.Lock()

    def path(self, frame, model, prompt):
        return self.folder / model / prompt_digest(prompt)[:16] / f"{frame_digest(frame)[:32]}.json"

    def dearest(self, model, input_tokens, max_tokens):
        """The most a call can cost: its input tokens and its whole output limit."""
        return cost(model, {"input_tokens": input_tokens, "output_tokens": max_tokens}, self.prices)

    def kept(self, frame, model, prompt):
        """The kept record ({answer, usage, cost, ...}) or None."""
        f = self.path(frame, model, prompt)
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def ledger(self):
        f = self.folder / "ledger.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"total": 0.0, "calls": []}

    def ask(self, frame, model, prompt, call, most):
        """The model's answer about this frame for this prompt: kept, or asked through `call()`
        (which returns (answer, usage)) when the budget allows `most` more dollars."""
        with self.lock:
            got = self.kept(frame, model, prompt)
            if got is not None:
                self.stats["kept"] += 1
                return got["answer"]
            if self.replay:
                raise NotKept(f"no kept answer of {model} for this screen and prompt (the bench replays kept answers only)")
            if model not in self.prices:
                raise OverBudget(f"no price known for {model}: its cost cannot be held to the budget")
            if self.spent + most > self.budget + 1e-12:
                self.stats["refused"] += 1
                raise OverBudget(f"call to {model} refused: {self.spent:.4f} USD spent of the run's {self.budget:.4f}, "
                                 f"and it may cost up to {most:.4f}")
            t0 = time.perf_counter()
            answer, usage = call()
            usage = dict(usage or {})
            dollars = cost(model, usage, self.prices)
            self.spent += dollars
            self.stats["asked"] += 1
            record = {"answer": answer, "usage": usage, "cost": round(dollars, 6), "model": model,
                      "prompt_sha256": prompt_digest(prompt), "frame_sha256": frame_digest(frame),
                      "seconds": round(time.perf_counter() - t0, 3), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            _write(self.path(frame, model, prompt), record)
            ledger = self.ledger()
            ledger["total"] = round(ledger["total"] + dollars, 6)
            ledger["calls"].append({k: record[k] for k in ("model", "cost", "time", "prompt_sha256", "frame_sha256")}
                                   | {"usage": usage})
            _write(self.folder / "ledger.json", ledger)
            return answer
