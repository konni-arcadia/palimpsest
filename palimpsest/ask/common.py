# SPDX-License-Identifier: AGPL-3.0-only
"""Shared helpers: environment, the Claude client, and frame encoding."""

import base64
import io
import json
import os
import time
from pathlib import Path

import anthropic
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL = os.environ.get("PALIMPSEST_MODEL", "claude-opus-5-5")


def load_env():
    """Read KEY=value lines from the repository's .env (or PALIMPSEST_ENV_FILE) into the
    environment, without overriding."""
    env = Path(os.environ.get("PALIMPSEST_ENV_FILE") or ROOT / ".env")
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def client(backend=None):
    """The model client: the Anthropic API (`api`, the default) or a Claude Code process on the
    Claude subscription (`claude-code`, claude_code.py). PALIMPSEST_BACKEND sets it when not given."""
    load_env()
    backend = backend or os.environ.get("PALIMPSEST_BACKEND", "api")
    if backend == "claude-code":
        from palimpsest.ask.claude_code import ClaudeCode
        return ClaudeCode(max_calls=int(os.environ.get("PALIMPSEST_CLAUDE_CODE_MAX_CALLS", "500")))
    return anthropic.Anthropic(max_retries=4)


def frame_block(path, scale=3):
    """A frame as an image block, upscaled with nearest-neighbour so pixel fonts stay sharp."""
    img = Image.open(path).convert("RGB")
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def ask(c, system, content, schema, effort="low", max_tokens=16000, model=None, speed=None, web=False):
    """One structured call. Returns (parsed JSON or None, stats). `speed="fast"`: fast mode
    (Opus 5.5: about twice as fast, at twice the price); on its own rate limit the call is made
    again at standard speed. `web`: the model may search the web first (the API's web search
    tool, Claude Code's WebSearch and WebFetch); `stats["web_searches"]` counts the searches."""
    model = model or MODEL
    if getattr(c, "backend", None) == "claude-code":
        return c.ask(system, content, schema, effort=effort, max_tokens=max_tokens, model=model, speed=speed, web=web)
    if web:
        return ask_web(c, system, content, schema, effort, max_tokens, model)
    # Haiku has no server-side fallback model; its refusals are counted as they come.
    fallback = {} if "haiku" in model else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    t = time.perf_counter()
    # The system prompt is the same on every call: cache it. The marker sits on it rather than at
    # the end, so the frame, which is never sent twice, is not written to the cache.
    request = dict(
        model=model, max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        **fallback,
    )
    try:
        r = c.beta.messages.create(**request, **({"speed": speed} if speed else {}))
    except anthropic.RateLimitError:
        if not speed:
            raise
        r = c.beta.messages.create(**request)  # fast mode has its own rate limit
    stats = {"seconds": round(time.perf_counter() - t, 2), "stop": r.stop_reason, "model": r.model,
             "effort": effort, "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
             "cache_read_tokens": r.usage.cache_read_input_tokens or 0,
             "cache_write_tokens": r.usage.cache_creation_input_tokens or 0,
             "speed": getattr(r.usage, "speed", None) or "standard"}
    if r.stop_reason == "refusal":
        return None, stats
    text = next((b.text for b in r.content if b.type == "text"), None)
    return (json.loads(text) if text else None), stats


WEB_TOOLS = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
             {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 4}]
WEB_PAUSES = 4  # a long search turn stops with pause_turn: sent back this many times at most


def ask_web(c, system, content, schema, effort, max_tokens, model):
    """`ask` with the API's web search and fetch tools (server tools: no loop of ours but for
    pause_turn). The answer is asked in the schema's form (structured output); should the API
    refuse that form with these tools, the schema is stated in the request and checked here."""
    from palimpsest.ask.claude_code import check, parse
    messages = [{"role": "user", "content": content}]
    request = dict(model=model, max_tokens=max_tokens, system=system, tools=WEB_TOOLS,
                   output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    t = time.perf_counter()
    stats = {"model": model, "effort": effort, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
             "cache_write_tokens": 0, "speed": "standard", "web_searches": 0, "web_fetches": 0}
    for _ in range(WEB_PAUSES + 1):
        try:
            r = c.messages.create(**request, messages=messages)
        except anthropic.BadRequestError:
            if "format" not in request["output_config"]:
                raise
            request["output_config"] = {"effort": effort}
            messages = [{"role": "user", "content": list(content) + [
                {"type": "text", "text": "Answer with one JSON object and nothing else, matching this JSON schema:\n"
                                         + json.dumps(schema)}]}]
            stats["schema_in_prompt"] = True
            r = c.messages.create(**request, messages=messages)
        u = r.usage
        stats["input_tokens"] += u.input_tokens
        stats["output_tokens"] += u.output_tokens
        stats["cache_read_tokens"] += u.cache_read_input_tokens or 0
        stats["cache_write_tokens"] += u.cache_creation_input_tokens or 0
        used = getattr(u, "server_tool_use", None)
        stats["web_searches"] += getattr(used, "web_search_requests", 0) or 0
        stats["web_fetches"] += getattr(used, "web_fetch_requests", 0) or 0
        stats["model"], stats["stop"] = r.model, r.stop_reason
        if r.stop_reason != "pause_turn":
            break
        messages = messages + [{"role": "assistant", "content": r.content}]
    stats["seconds"] = round(time.perf_counter() - t, 2)
    if r.stop_reason == "refusal":
        return None, stats
    # The answer is the text after the last tool result (the model may write before searching).
    last = max((i for i, b in enumerate(r.content) if b.type.endswith("_tool_result")), default=-1)
    text = "".join(b.text for b in r.content[last + 1:] if b.type == "text")
    try:
        got = parse(text)
    except ValueError:
        return None, stats | {"invalid": "not JSON"}
    err = check(got, schema)
    return (None, stats | {"invalid": err}) if err else (got, stats)

