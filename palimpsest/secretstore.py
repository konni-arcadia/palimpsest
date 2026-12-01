# SPDX-License-Identifier: AGPL-3.0-only
"""The keys and tokens the server uses, set from the settings page, write-only.

Each secret is one `NAME=value` line of the machine's `.env` (the repository root's, the file
`common.load_env` reads at start; PALIMPSEST_ENV_FILE names another, for tests). Setting one
replaces or appends its line and clearing one removes it, every other line and comment kept as
it was; the file is written to a temporary file next to it and renamed over it, mode 600 where
the system has modes. The value is put in the server's environment at once.

Nothing here gives a value back: `status` says whether each secret is set and its last four
characters (none for a value shorter than 12), and that is all the pages, the journal or the
logs ever see.
"""

import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# By name on the page: (environment variable, label, what it is for).
SECRETS = {
    "anthropic": ("ANTHROPIC_API_KEY", "Anthropic API key", "for the API backend; paid per call"),
    "subscription": ("CLAUDE_CODE_OAUTH_TOKEN", "Claude subscription token",
                     "for the Subscription backend where Claude Code is not logged in (from `claude setup-token`)"),
    "local": ("PALIMPSEST_LOCAL_KEY", "Local model key", "the key llama-server was started with (--api-key)"),
}
VALUE = re.compile(r"[\x21-\x7e]{8,4096}")  # printable ASCII, no space, no quote needed


def env_file():
    return Path(os.environ.get("PALIMPSEST_ENV_FILE") or ROOT / ".env")


def status():
    """Whether each secret is set, from the server's environment: no value, at most its last four characters."""
    out = {}
    for name, (var, label, text) in SECRETS.items():
        v = os.environ.get(var) or ""
        out[name] = {"label": label, "text": text, "variable": var, "set": bool(v),
                     "last4": v[-4:] if len(v) >= 12 else None}
    return out


def check(value):
    """Why a value cannot be stored, or None."""
    if not isinstance(value, str) or not VALUE.fullmatch(value) or "#" in value:
        return "a key is 8 to 4096 printable characters, without spaces or #"
    return None


def write(var, value, path=None):
    """Sets `var` to `value` in the env file, or removes its line when `value` is None."""
    path = Path(path or env_file())
    text = path.read_bytes().decode("utf-8") if path.exists() else ""  # as is: CRLF kept
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    line = re.compile(rf"^\s*(export\s+)?{re.escape(var)}\s*=")
    out, done = [], False
    for l in lines:
        if line.match(l):
            if value is not None and not done:
                out.append(f"{var}={value}")
            done = True  # a second line for the same name is dropped
            continue
        out.append(l)
    if value is not None and not done:
        out.append(f"{var}={value}")
    body = newline.join(out) + (newline if out else "")
    fd, tmp = tempfile.mkstemp(prefix=".env.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def store(name, value):
    """Sets (`value`) or clears (None) the secret `name` in the env file and the environment.
    Returns (variable, error)."""
    if name not in SECRETS:
        return None, "no such secret"
    var = SECRETS[name][0]
    if value is not None:
        error = check(value)
        if error:
            return var, error
    write(var, value)
    if value is None:
        os.environ.pop(var, None)
    else:
        os.environ[var] = value
    return var, None
