# SPDX-License-Identifier: AGPL-3.0-only
"""The `claude-code` backend: model calls answered through a long-lived Claude Code process,
on the Claude subscription it is logged in with, instead of the Anthropic API.

`ClaudeCode` is a drop-in for the API client given to `common.ask`: `ask` sees it and calls
`ClaudeCode.ask` with the same arguments, which returns the same `(parsed JSON or None, stats)`.

How a call goes:
- One `claude -p --input-format stream-json --output-format stream-json` process per set of
  process-wide options (model, effort, speed, output cap, system prompt, schema), started once
  and kept running: a warm call pays no start-up. At most `POOL` sets of options live; the least
  recently used is stopped first.
- Calls at the same time (the server's translations in flight): one process answers one call
  at a time, so a set of options gets up to `parallel` processes (`set_parallel`, at most
  `MOST`), started as calls come while the others are busy; past that, a call waits for the
  first process free. Each process holds about 300 MB of memory.
- The call's system prompt is the process's own `--system-prompt` (Claude Code's default prompt
  is replaced, so its tools, project instruction files and coding instructions never reach the model). The
  screenshot images and texts go as one user message, the schema is stated in it, the answer is
  parsed and checked against the schema here; a bad answer is asked again once, in the same
  conversation, with what was wrong.
- After each call the conversation is cleared (`/clear`, answered locally, no model call), so
  every screen starts from the system prompt alone, as an API call does.

What maps to Claude Code and what does not:
- `model`: passed as `--model` (full ids work).
- `effort`: passed as `--effort`.
- `speed="fast"`: passed as the `fastMode` setting; whether the answer was fast shows in the
  `speed` stat Claude Code reports. Fast mode needs extra usage on a subscription: when it is
  not available the call runs at standard speed.
- `max_tokens`: `CLAUDE_CODE_MAX_OUTPUT_TOKENS` in the child's environment.
- `web=True` (the API's web search and fetch tools): Claude Code's own WebSearch and WebFetch,
  the only tools the process has, allowed without a prompt; the answer is the turn's last text.
- Not mapped: the API's server-side fallback models (a refusal is returned as `stop:
  "refusal"`, as with the API, and the caller's own fallback applies), the per-block
  `cache_control` (left out of the message: Claude Code places its own cache marks), and
  native structured output (the schema is enforced here, by checking and asking once more).

Login: the child gets the environment without `ANTHROPIC_*` variables (no API key from
`.env`, no proxy) and without the variables a parent Claude Code session sets for its own
children (every `CLAUDE*` variable except `CLAUDE_CODE_OAUTH_TOKEN` and `CLAUDE_CONFIG_DIR`), so it uses the CLI's
own subscription login (`claude auth login`) or a token from `claude setup-token` given as
`CLAUDE_CODE_OAUTH_TOKEN`.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict

POOL = 3  # sets of process-wide options kept running
MOST = 4  # processes per set of options answering at once, whatever is asked (`set_parallel`)
WEB = ("WebSearch", "WebFetch")  # the tools a call with `web` may use
SYSTEM_SUFFIX = ("\n\nAnswer with one JSON object and nothing else: no prose, no code fence. "
                 "It must match the JSON schema given at the end of the user's message.")


class CallCap(RuntimeError):
    """The run's cap on model calls is reached."""


class BackendError(RuntimeError):
    """Claude Code answered with an error (login, quota, network) instead of a model answer."""


def child_env(max_tokens):
    """The environment for the Claude Code child: no API key, no parent session's variables."""
    keep = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ANTHROPIC_") and (not k.startswith("CLAUDE") or k in keep)}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
    env["DISABLE_AUTOUPDATER"] = "1"
    return env


def check(value, schema, path="$"):
    """The first way `value` breaks `schema` (the subset the pipeline's schemas use), or None."""
    if "anyOf" in schema:
        return None if any(check(value, s, path) is None for s in schema["anyOf"]) else f"{path}: matches no allowed form"
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    t = schema.get("type")
    if t == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            return f"{path}: an integer is expected"
    elif t == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"{path}: a number is expected"
    elif t in kinds and not isinstance(value, kinds[t]):
        return f"{path}: a {t} is expected"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: must be one of {schema['enum']}"
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in value:
                return f"{path}: missing {k!r}"
        for k, v in value.items():
            if k in props:
                err = check(v, props[k], f"{path}.{k}")
                if err:
                    return err
            elif schema.get("additionalProperties") is False:
                return f"{path}: unexpected {k!r}"
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            err = check(v, schema["items"], f"{path}[{i}]")
            if err:
                return err
    return None


def parse(text):
    """The JSON object in a reply, tolerating a code fence around it."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    s = s.strip()
    if not s.startswith("{"):
        i = s.find("{")
        s = s[i:] if i >= 0 else s
    return json.loads(s)


class Worker:
    """One running Claude Code process and its conversation."""

    def __init__(self, cmd, env, cwd):
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=env, cwd=cwd,
                                     bufsize=1)  # UTF-8 both ways: Windows defaults to its code page
        self.calls = 0
        self.pending_clear = False
        self.lock = threading.Lock()
        self.busy = False     # taken for a call (ClaudeCode.worker)
        self.retired = False  # its options went from the pool while it answered: stopped after

    def alive(self):
        return self.proc.poll() is None

    def send(self, content):
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def turn(self, t0, web=False):
        """Reads events to the end of a turn: (result event, first text token time, other events).
        `ev["_tools"]` names the tools the model called (WebSearch, WebFetch)."""
        first, extra, text, tools = None, [], [], []
        for line in self.proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("type")
            if kind == "stream_event":
                e = ev.get("event", {})
                if first is None and e.get("type") == "content_block_delta" \
                        and e.get("delta", {}).get("type") == "text_delta":
                    first = time.perf_counter() - t0
            elif kind == "assistant":
                blocks = ev.get("message", {}).get("content", [])
                text += [b.get("text", "") for b in blocks if b.get("type") == "text"]
                tools += [b.get("name") for b in blocks if b.get("type") == "tool_use"]
            elif kind == "result":
                # With tools, the model may write before it searches: the answer is the last
                # message's text, which the result event repeats.
                ev["_text"] = ev["result"] if web and isinstance(ev.get("result"), str) else "".join(text)
                ev["_tools"] = tools
                return ev, first, extra
            elif kind not in ("system", "user"):
                extra.append(ev)
        raise BackendError("Claude Code ended without an answer")

    def clear(self):
        """Ends the conversation; its reply is read before the next message."""
        self.send([{"type": "text", "text": "/clear"}])
        self.pending_clear = True

    def drain(self):
        if self.pending_clear:
            self.turn(time.perf_counter())
            self.pending_clear = False

    def stop(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class ClaudeCode:
    """The backend. `max_calls` caps the model calls (retries included) for the whole run."""

    backend = "claude-code"

    def __init__(self, max_calls=40, binary=None, cwd=None):
        self.binary = binary or shutil.which("claude") or "claude"
        self.max_calls = max_calls
        self.calls = 0
        self.cwd = cwd or tempfile.mkdtemp(prefix="palimpsest-cc-")  # no project files nearby
        self.workers = OrderedDict()  # options: [Worker]
        self.parallel = 1
        self.lock = threading.Lock()
        self.free = threading.Condition(self.lock)  # a process became free

    def command(self, model, effort, speed, system, web=False):
        # With web, only Claude Code's web tools, allowed without asking: no file, shell or MCP tool.
        tools = ["--tools", ",".join(WEB), "--allowedTools", *WEB] if web else ["--tools", ""]
        cmd = [self.binary, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
               "--verbose", "--include-partial-messages", "--model", model, *tools,
               "--system-prompt", system + SYSTEM_SUFFIX, "--setting-sources", "", "--strict-mcp-config",
               "--no-session-persistence", "--permission-mode", "default"]
        if effort:
            cmd += ["--effort", effort]
        if speed == "fast":
            cmd += ["--settings", json.dumps({"fastMode": True})]
        return cmd

    def set_parallel(self, n):
        """How many processes per set of options may answer at once (1 to MOST)."""
        with self.lock:
            self.parallel = max(1, min(MOST, int(n)))
            self.free.notify_all()

    def worker(self, model, effort, speed, max_tokens, system, web=False):
        """A free running process for these options, taken for one call (`done` gives it back),
        started if none is free and there is room for another, else waited for: (worker,
        started now)."""
        key = (model, effort, speed, max_tokens, system, web)
        with self.lock:
            while True:
                ws = [w for w in self.workers.get(key, []) if w.alive() or w.busy]
                self.workers[key] = ws
                self.workers.move_to_end(key)
                w = next((w for w in ws if not w.busy), None)
                if w is not None:
                    w.busy = True
                    return w, False
                if len(ws) < self.parallel:
                    w = Worker(self.command(model, effort, speed, system, web), child_env(max_tokens), self.cwd)
                    w.busy = True
                    ws.append(w)
                    while len(self.workers) > POOL:
                        for old in self.workers.popitem(last=False)[1]:
                            if old.busy:
                                old.retired = True  # stopped once its call is answered
                            else:
                                old.stop()
                    return w, True
                self.free.wait()

    def done(self, w):
        """A process's call is answered: free for the next, or stopped if its options went."""
        with self.lock:
            w.busy = False
            self.free.notify_all()
        if w.retired:
            w.stop()

    def warm(self, system, model, effort="low", speed=None, max_tokens=16000):
        """Starts the process for these options ahead of the first call."""
        self.done(self.worker(model, effort, speed, max_tokens, system)[0])

    def ask(self, system, content, schema, effort="low", max_tokens=16000, model=None, speed=None, web=False):
        """`web`: the model may use WebSearch and WebFetch before answering (`web_searches`,
        `web_fetches` in the stats count its calls)."""
        w, cold = self.worker(model, effort, speed, max_tokens, system, web)
        try:
            return self.call(w, cold, content, schema, effort, web)
        finally:
            self.done(w)

    def call(self, w, cold, content, schema, effort, web):
        with w.lock:
            t = time.perf_counter()
            w.drain()
            stats = {"backend": "claude-code", "cold": cold, "effort": effort, "retries": 0,
                     "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                     "api_seconds": 0.0, "equivalent_cost": 0.0}
            if web:
                stats.update(web_searches=0, web_fetches=0)
            # The API's cache marks are not Claude Code's to set (it places its own): left out.
            message = [{k: v for k, v in b.items() if k != "cache_control"} for b in content] + [
                {"type": "text", "text": "JSON schema of the answer:\n" + json.dumps(schema)}]
            result = None
            try:
                for attempt in range(2):
                    with self.lock:
                        if self.calls >= self.max_calls:
                            raise CallCap(f"Claude Code call cap reached ({self.max_calls})")
                        self.calls += 1
                    w.send(message)
                    ev, first, extra = w.turn(t, web)
                    if web:
                        stats["web_searches"] += ev["_tools"].count("WebSearch")
                        stats["web_fetches"] += ev["_tools"].count("WebFetch")
                    w.calls += 1
                    self.account(stats, ev, extra)
                    if attempt == 0:
                        stats["first_token"] = round(first, 2) if first else None
                    if ev.get("is_error") or ev.get("api_error_status"):
                        why = ev.get("result") or ev.get("subtype") or "error"
                        if ev.get("api_error_status") == 429:  # backed off by the caller (palimpsest/flight.py)
                            why = f"rate limit (429): {why}"
                        raise BackendError(why)
                    if stats["stop"] == "refusal":
                        break
                    try:
                        result = parse(ev["_text"])
                        err = check(result, schema)
                    except (json.JSONDecodeError, ValueError) as e:
                        result, err = None, f"not JSON ({e})"
                    if err is None:
                        break
                    stats["invalid"] = err
                    result = None
                    if attempt == 0:
                        stats["retries"] = 1
                        message = [{"type": "text", "text": f"That answer is not valid: {err}. Answer again with "
                                                            "the JSON object only, matching the schema."}]
            finally:
                if w.alive():
                    w.clear()
            stats["seconds"] = round(time.perf_counter() - t, 2)
            stats["api_seconds"] = round(stats["api_seconds"], 2)
            stats["equivalent_cost"] = round(stats["equivalent_cost"], 5)
            return result, stats

    @staticmethod
    def account(stats, ev, extra):
        """Adds one turn's result event to the stats: tokens, model, speed, quota events."""
        u = ev.get("usage") or {}
        stats["input_tokens"] += u.get("input_tokens", 0)
        stats["output_tokens"] += u.get("output_tokens", 0)
        stats["cache_read_tokens"] += u.get("cache_read_input_tokens", 0)
        stats["cache_write_tokens"] += u.get("cache_creation_input_tokens", 0)
        stats["speed"] = u.get("speed") or "standard"
        stats["stop"] = ev.get("stop_reason") or ("error" if ev.get("is_error") else None)
        stats["api_seconds"] += (ev.get("duration_api_ms") or 0) / 1000
        # What the same tokens would cost on the API, as Claude Code counts it; not a charge.
        stats["equivalent_cost"] += ev.get("total_cost_usd") or 0
        models = list((ev.get("modelUsage") or {}).keys())
        if models:
            stats["model"] = models[0]
        for e in extra:
            if e.get("type") == "rate_limit_event":
                stats["rate_limit"] = e.get("rate_limit_info") or e

    def close(self):
        """Stops every process, each once its call in flight, if any, is answered."""
        with self.lock:
            workers = [w for ws in self.workers.values() for w in ws]
            self.workers.clear()
        for w in workers:
            with w.lock:
                w.stop()
