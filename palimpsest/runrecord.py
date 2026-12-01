# SPDX-License-Identifier: AGPL-3.0-only
"""The run record: what every check, bench and server start leaves behind, so that a result can
be told from another later: when it ran, on which machine and under which load, on which code
(commit, branch, checkout, uncommitted changes), with which settings, seed, cases and tools.

One folder per run, written by one process: `<data>/runs/<id>/manifest.json`, `diff.patch` when
the checkout has uncommitted changes, and whatever the run puts beside them (its table). The
identifier holds the date, the time, the machine and four random hex digits, so two machines or
two worktrees never write the same folder and their runs meet by plain copy.

    with runrecord.start("bench", what={...}, seeds={...}, settings={...}) as run:
        ...                       # run.folder: where the run keeps its files
        run.reading(seconds)      # each screen read: the median is the witness of a loaded machine
        run.set(outcome="worse")  # anything known later

Reading them (the `wb` script at the repository's root calls this file):

    wb why [RUN]          a run's conditions (the last run when none is named)
    wb why RUN RUN        only what differs between two runs, and whether they compare
    wb table [--kind K] [--last N]   the runs, by code version, case and machine
    wb counts RUN RUN [RUN...]       whether benches made on several machines counted the same

A RUN is an identifier, its end (the four hex digits are enough when unique), or `last`,
`last-1`... in the order the runs started. Only the standard library: this file runs on any
Python 3.9, on a machine with no git (a copy of the code made by `git archive`).
"""

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from palimpsest import journal  # noqa: E402  (build: the code's commit, branch and checkout)

MANIFEST = 1  # the manifest's own version
# Environment variables kept as they are: they change what a run does or how fast.
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED", "PYTHONIOENCODING",
       "PALIMPSEST_FRAMES", "PALIMPSEST_SEEDS", "PALIMPSEST_CORE", "PALIMPSEST_LOCAL_URL",
       "PALIMPSEST_SPEECH_URL", "PALIMPSEST_VOICE_URL", "PALIMPSEST_FREEZE_RHYTHM")
# Kept as "set" only: whether a key was there, never its value.
ENV_SET = ("ANTHROPIC_API_KEY", "PALIMPSEST_LOCAL_KEY")
LIBRARIES = ("numpy", "pillow", "onnxruntime", "opencv-python-headless", "meikiocr", "rapidocr", "anthropic",
             "pyobjc-framework-Vision", "uharfbuzz", "freetype-py")
PATCH_MOST = 2_000_000  # bytes of diff.patch kept; a larger difference keeps its digest only
SLOWER = 1.5  # a median reading time this many times another's: the machine was not in the same state
SCREENS = 10  # screens read at least for a median reading time to tell anything
LOAD_APART = 2.0  # load averages this far apart (and one half as much again as the other) say the same
TIMES = ("ms50", "ms99")  # a bench's counts that are times: never the same twice, never compared
# What is said of the counts of two runs made on two machines (step 5).
COUNTS_SAME = ("COUNTS COMPARE: the same kind of processor, libraries, models and fonts on both (two such hosts "
               "counted the same); `wb counts` with the two runs checks it.")
COUNTS_TOOLS = ("COUNTS: compare only if `wb counts` with the two runs says they counted the same: "
                "the tools differ")
COUNTS_PROCESSOR = ("COUNTS MAY DIFFER: two kinds of processor ({}): the reading models do not read every frame "
                    "the same on both (a few lines in a hundred). Compare two versions on the same machine; "
                    "`wb counts` with the two runs says which cases moved.")
PROCESSORS = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


# ---- what a run records ------------------------------------------------------------------------

def git(folder, *args):
    try:
        done = subprocess.run(["git", *args], cwd=str(folder), capture_output=True, timeout=20)
        return done.stdout if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def code(here=None):
    """The code a run is made with: `journal.build()` (commit, changed, branch, checkout's
    name), the checkout's path, whether it is a linked worktree, and the uncommitted difference
    as one digest (tracked files changed and files not yet tracked). Returns (fields, patch):
    the patch is the difference itself, None when there is none."""
    here = Path(here) if here else HERE
    out = dict(journal.build(here))
    top = git(here, "rev-parse", "--show-toplevel")
    if top is None or not out.get("commit"):
        # No git: a copy of the code made elsewhere, named by its folder, with what the
        # launcher left beside it: the checkout it was copied from and its uncommitted changes.
        if not (HERE / "copied.py").exists():  # a release: no git, no launcher beside it
            return {**out, "path": str(here.parent), "from": "release"}, None
        import importlib.util  # by its path: a bench takes this folder off the modules' path
        spec = importlib.util.spec_from_file_location("_workbench_copied", HERE / "copied.py")
        copied = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copied)
        return copied.code(here.parent)
    top = Path(top.decode().strip())
    own, common = (git(here, "rev-parse", "--path-format=absolute", a) for a in ("--git-dir", "--git-common-dir"))
    out.update(path=str(top), worktree=bool(own and common and own.strip() != common.strip()), **{"from": "git"})
    diff = git(top, "diff", "HEAD", "--binary") or b""
    others = (git(top, "ls-files", "--others", "--exclude-standard", "-z") or b"").decode("utf-8", "replace")
    untracked = sorted(n for n in others.split("\0") if n)
    patch = diff
    for name in untracked:  # a file not yet tracked changes what runs as much as an edit does
        try:
            body = (top / name).read_bytes()
        except OSError:
            continue
        patch += f"\n--- untracked: {name} sha256 {hashlib.sha256(body).hexdigest()}\n".encode()
        if b"\0" not in body[:8192]:
            patch += body
    if patch:
        out.update(dirty=True, diff_sha256=hashlib.sha256(patch).hexdigest(),
                   changed=sorted(set((git(top, "diff", "HEAD", "--name-only") or b"").decode().split()) | set(untracked)))
    return out, patch or None


def load():
    """How busy the machine is: (figure, how it was taken). The 1-minute load average where the
    system has one; on Windows, which has none, the processors busy over a quarter of a second
    (GetSystemTimes: the share of time not idle, times the processors): the same scale while the
    machine is not saturated, capped at the number of processors beyond."""
    try:
        return round(os.getloadavg()[0], 2), "1-minute load average"
    except (AttributeError, OSError):
        pass
    try:
        import ctypes

        def times():
            idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
            return idle.value, kernel.value + user.value  # kernel time includes idle time
        i0, t0 = times()
        time.sleep(0.25)
        i1, t1 = times()
        busy = 1 - (i1 - i0) / max(1, t1 - t0)
        return round(busy * (os.cpu_count() or 1), 2), "processors busy over 0.25 s (GetSystemTimes)"
    except Exception:  # noqa: BLE001
        return None, "not known"


def priority():
    """The process's priority: its nice value, or Windows' priority class."""
    try:
        return os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError):
        pass
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p  # a handle is 64 bits wide: not ctypes' default int
        k.GetPriorityClass.argtypes = [ctypes.c_void_p]
        return {0x40: "idle", 0x4000: "below normal", 0x20: "normal", 0x8000: "above normal", 0x80: "high",
                0x100: "realtime"}.get(k.GetPriorityClass(k.GetCurrentProcess()), "unknown")
    except Exception:  # noqa: BLE001
        return None


def allowed():
    """The processors this process may run on, when it is held to some of them (`taskset` on
    Linux); None where the system does not say."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def machine():
    figure, how = load()
    return {"name": platform.node().split(".")[0], "os": platform.system(), "os_version": platform.release(),
            "arch": platform.machine(), "processors": os.cpu_count(), "allowed": allowed(), "load_start": figure,
            "load_end": None, "load_how": how, "priority": priority()}


def environment():
    out = {k: os.environ[k] for k in ENV if os.environ.get(k)}
    out.update({k: "set" for k in ENV_SET if os.environ.get(k)})
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digests(paths):
    """Files by name and the first 16 hex digits of their sha256 (None for a missing file):
    always of the bytes. (A blob of the Hugging Face cache is named by 64 hex digits that are
    its sha256 on one machine and not on another: the name told the same models apart.)"""
    out = {}
    for p in paths:
        p = Path(p)
        try:
            out[p.name] = sha256_file(p.resolve())[:16]
        except OSError:
            out[p.name] = None
    return out


def tree_digest(folder, skip=lambda rel: False):
    """A folder's content as one sha256 (file names and bytes), or None when it is not there."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if p.is_file() and not skip(rel) and not rel.name.startswith("._") and rel.name != ".DS_Store":
            h.update(rel.as_posix().encode("utf-8") + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def reading_models():
    """The reading models' files, found without loading a library: MeikiOCR's in the Hugging
    Face cache, RapidOCR's in its package."""
    found = []
    hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    found += sorted(hub.glob("models--*meiki*/snapshots/*/*.onnx"))
    try:
        import importlib.util
        spec = importlib.util.find_spec("rapidocr")
        for where in (spec.submodule_search_locations or ()) if spec else ():
            found += sorted(Path(where).glob("models/*.onnx"))
    except (ImportError, ValueError):
        pass
    return found


def tools(models=None, fonts=()):
    """Python, the libraries that matter (as installed, none loaded), and the reading models
    and fonts by their files' digests. (A film core is built from a version's code: a bench
    keeps its digest with the version it measured.)"""
    from importlib import metadata
    libraries = {}
    for name in LIBRARIES:
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    out = {"python": platform.python_version(), "libraries": libraries,
           "models": digests(reading_models() if models is None else models), "fonts": digests(fonts)}
    try:  # how the writer lays text out (asked by name: the same on every machine), and whether this
        # machine's Pillow could shape with raqm (a Linux wheel can: the same text drawn narrower)
        import importlib.util
        from PIL import features
        spec = importlib.util.spec_from_file_location("textlayout", HERE / "draw" / "textlayout.py")
        layout = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(layout)
        out["text_layout"] = layout.NAME
        out["pillow_raqm"] = bool(features.check("raqm"))
    except Exception:  # noqa: BLE001  (no Pillow here: not a run that draws)
        pass
    return out


def launch():
    """Who launched the run and how. A launcher names itself in WB_LAUNCHER; one on another
    machine leaves a file (WB_LAUNCH names it) with its own machine, checkout and command."""
    out = {"launcher": os.environ.get("WB_LAUNCHER"), "user": os.environ.get("USER") or os.environ.get("USERNAME"),
           "argv": sys.argv, "cwd": os.getcwd(), "pid": os.getpid()}
    note = os.environ.get("WB_LAUNCH")
    if note:
        try:
            out["from"] = json.loads(Path(note).read_text(encoding="utf-8"))
            out["launcher"] = out["launcher"] or out["from"].get("launcher")
        except (OSError, ValueError) as e:
            out["from"] = {"error": repr(e)}
    return out


def launch_note(launcher, argv):
    """What a launcher on this machine sends with a run made on another: itself, this machine,
    the checkout it was launched from and its command line."""
    fields, _ = code()
    return {"launcher": launcher, "machine": platform.node().split(".")[0], "argv": list(argv), "code": fields,
            "at": time.strftime("%Y-%m-%d %H:%M:%S")}


def runs_folder():
    """Where runs are kept: PALIMPSEST_RUNS, else `data/runs` of the repository (a worktree has
    no data folder of its own: the main checkout's), else beside this copy of the code."""
    if os.environ.get("PALIMPSEST_RUNS"):
        return Path(os.environ["PALIMPSEST_RUNS"])
    common = git(HERE, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return (Path(common.decode().strip()).parent if common else ROOT) / "data" / "runs"


def summary(seconds):
    """Reading times as the manifest keeps them: the median, the ninth decile, how many."""
    seconds = sorted(s for s in seconds if s is not None)
    if not seconds:
        return None
    return {"median_ms": round(1000 * statistics.median(seconds), 1),
            "p90_ms": round(1000 * seconds[min(len(seconds) - 1, int(0.9 * len(seconds)))], 1), "screens": len(seconds)}


# ---- a run -------------------------------------------------------------------------------------

class Run:
    """A run being made: its folder and its manifest, written at the start (outcome "running")
    and again at each `set` and at the end."""

    def __init__(self, kind, root=None, here=None, **fields):
        self.root = Path(root) if root else runs_folder()
        where = machine()
        slug = re.sub(r"[^a-z0-9]+", "-", where["name"].lower()).strip("-") or "machine"
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}-{secrets.token_hex(2)}"
        self.folder = self.root / self.id
        self.folder.mkdir(parents=True)
        self.started, self.times, self.done = time.time(), [], False
        fields.setdefault("tools", tools())
        made_with, patch = code(here)
        self.manifest = {"manifest": MANIFEST, "id": self.id, "kind": kind,
                         "start": time.strftime("%Y-%m-%d %H:%M:%S"), "end": None, "seconds": None,
                         "outcome": "running", "machine": where, "code": made_with, "settings": {},
                         "env": environment(), "launch": launch(), **fields}
        if patch:
            if len(patch) <= PATCH_MOST:
                (self.folder / "diff.patch").write_bytes(patch)
            else:
                self.manifest["code"]["patch"] = f"not kept: {len(patch)} bytes"
        self.write()

    def write(self):
        tmp = self.folder / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, self.folder / "manifest.json")

    def set(self, **fields):
        self.manifest.update(fields)
        self.write()

    def reading(self, seconds, every=20):
        """A screen read in `seconds`. The manifest is brought up to date every `every` screens:
        a server that is killed keeps what it had."""
        self.times.append(seconds)
        if every and len(self.times) % every == 0:
            self.manifest["reading"] = summary(self.times)
            self.write()

    def finish(self, outcome=None, **fields):
        if self.done:
            return
        self.done = True
        self.manifest.update(fields)
        if self.times:
            self.manifest["reading"] = dict(self.manifest.get("reading") or {}, **summary(self.times))
        self.manifest["machine"]["load_end"] = load()[0]
        if outcome or self.manifest["outcome"] == "running":
            self.manifest["outcome"] = outcome or "ok"
        self.manifest.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - self.started, 1))
        self.write()
        note = os.environ.get("WB_LAUNCH")
        if note:  # a launcher on another machine reads here which folder to bring back
            try:
                Path(note + ".run").write_text(self.id + "\n", encoding="utf-8")
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        """The outcome when none was set: a clean end "ok", an exit status or an error "failed"
        with what was said. Never hides the error."""
        if kind is None or (kind is SystemExit and error.code in (0, None)):
            self.finish()
        elif kind is SystemExit:
            said = {} if isinstance(error.code, int) else {"error": str(error.code)}
            self.finish(None if self.manifest["outcome"] != "running" else "failed", **said)
        elif kind is KeyboardInterrupt:
            self.finish("interrupted")
        else:
            self.finish("failed", error=f"{kind.__name__}: {error}")
        return False


def start(kind, root=None, here=None, **fields):
    return Run(kind, root, here, **fields)


# ---- reading runs ------------------------------------------------------------------------------

def manifests(root=None):
    """Every run of a folder, in the order they started."""
    out = []
    for p in sorted(Path(root or runs_folder()).glob("*/manifest.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda m: (m.get("start") or "", m.get("id") or ""))


def find(name, root=None):
    """A run by its identifier, the end of it, or `last`, `last-1`..."""
    runs = manifests(root)
    back = re.fullmatch(r"last(?:-(\d+))?", name)
    if back:
        k = int(back.group(1) or 0)
        if k >= len(runs):
            raise SystemExit(f"no run {name}: {len(runs)} runs under {root or runs_folder()}")
        return runs[-1 - k]
    hits = [m for m in runs if m["id"] == name] or [m for m in runs if m["id"].endswith(name)]
    if len(hits) != 1:
        raise SystemExit(f"{name}: {'no such run' if not hits else 'several runs: ' + ', '.join(m['id'] for m in hits)}")
    return hits[0]


def short(v, most=70):
    if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{20,}", v):
        return v[:12]
    if v is None:
        return "none"
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    if len(s) <= most:
        return s
    # A path is told by its end; anything else by its start.
    return "..." + s[3 - most:] if isinstance(v, str) and re.match(r"^(/|[A-Za-z]:[\\/])", s) else s[:most - 3] + "..."


def flat(v, prefix=""):
    """A nested value as dotted names: {"a": {"b": 1}} gives {"a.b": 1}; lists are kept whole."""
    if isinstance(v, dict) and v:
        out = {}
        for k, x in v.items():
            out.update(flat(x, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: v}


def versions_of(m):
    """The versions a run measured, as text: a bench's two refs; else the code it ran from."""
    vs = (m.get("what") or {}).get("versions")
    if vs:
        return " vs ".join(str(v.get("commit") or v.get("ref")) for v in vs)
    c = m.get("code") or {}
    return f"{c.get('commit') or c.get('checkout')}{'+' if c.get('dirty') else ''}"


# Each part of the comparison: its title and what of the manifest it reads.
PARTS = (
    ("Code", lambda m: {"code": {k: v for k, v in (m.get("code") or {}).items() if k != "changed"},
                        "measured": {v.get("role", str(n)): {k: x for k, x in v.items() if k != "role"}
                                     for n, v in enumerate((m.get("what") or {}).get("versions") or ())},
                        "launched from": ((m.get("launch") or {}).get("from") or {}).get("code")}),
    ("Load and reading time", lambda m: {"load": dict({k: (m.get("machine") or {}).get(k) for k in ("load_start", "load_end", "priority")},
                                                      jobs=m.get("jobs")),
                                         "reading": m.get("reading")}),
    ("Seed", lambda m: {"seed": m.get("seed"), "seeds": m.get("seeds")}),
    ("Settings", lambda m: {"settings": m.get("settings"), "env": m.get("env"), "translation": m.get("translation")}),
    ("What was run", lambda m: {"kind": m.get("kind"), "what": {k: v for k, v in (m.get("what") or {}).items() if k != "versions"}}),
    ("Versions of the tools", lambda m: {"tools": m.get("tools")}),
    ("Machine", lambda m: {"machine": {k: (m.get("machine") or {}).get(k)
                                       for k in ("name", "os", "os_version", "arch", "processors", "allowed", "load_how")},
                           "host": ((m.get("launch") or {}).get("from") or {}).get("host")}),
)


def two_machines(a, b):
    return (a.get("machine") or {}).get("name") != (b.get("machine") or {}).get("name")


def differences(a, b):
    """What differs between two manifests, part by part: {title: [(name, a's, b's)]}."""
    out = {}
    for title, read in PARTS:
        fa, fb = flat(read(a)), flat(read(b))
        rows = [(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb))
                if fa.get(k) != fb.get(k) and not (fa.get(k) in (None, {}, []) and fb.get(k) in (None, {}, []))]
        if rows:
            out[title] = rows
    if two_machines(a, b) and "Code" in out:
        # On two machines, some things under "Code" are the machine's and not the code's: where a
        # copy of the code lies; a film core as built there when what it is built from is the
        # same (`core_source`); and, when the commit and the uncommitted changes are the same on
        # both, how the code got there (a checkout or a copy of it, its branch, its folder).
        source = lambda m: {v.get("role"): v.get("core_source") for v in (m.get("what") or {}).get("versions") or ()}  # noqa: E731
        sa, sb = source(a), source(b)
        ca, cb = a.get("code") or {}, b.get("code") or {}
        copies = all(c.get("from") == "copy" for c in (ca, cb))
        same = bool(ca.get("commit")) and all(ca.get(k) == cb.get(k) for k in ("commit", "diff_sha256"))
        launched = [((m.get("launch") or {}).get("from") or {}).get("code") for m in (a, b)]
        measured = lambda m, role: next((v.get("commit") for v in (m.get("what") or {}).get("versions") or ()  # noqa: E731
                                         if v.get("role") == role and v.get("commit") != "worktree"), None)

        def machines(name):
            role = re.fullmatch(r"measured\.(\w+)\.core", name)
            ref = re.fullmatch(r"measured\.(\w+)\.ref", name)  # a commit named two ways (HEAD, its digits)
            return (name == "code.path" and copies) or \
                (same and name in ("code.path", "code.from", "code.branch", "code.checkout", "code.worktree", "code.copy",
                                   "code.copied_from", "code.dirty")) or \
                (name.startswith("launched from.") and not all(launched)) or \
                bool(ref and measured(a, ref.group(1)) and measured(a, ref.group(1)) == measured(b, ref.group(1))) or \
                bool(role and sa.get(role.group(1)) and sa.get(role.group(1)) == sb.get(role.group(1)))
        moved = [r for r in out["Code"] if machines(r[0])]
        if moved:
            out["Code"] = [r for r in out["Code"] if r not in moved]
            out["Machine"] = out.get("Machine", []) + moved
            if not out["Code"]:
                del out["Code"]
    return {title: out[title] for title, _ in PARTS if title in out}


def verdict(a, b, diff):
    """Whether two runs' results compare, said plainly: a line per reason they do not."""
    said = []
    names = lambda title: ", ".join(k for k, _, _ in diff.get(title, ()))  # noqa: E731
    if a.get("kind") != b.get("kind"):
        said.append(f"NOT COMPARABLE: two kinds of run ({a.get('kind')}, {b.get('kind')}).")
    elif "What was run" in diff:
        said.append(f"NOT COMPARABLE: they did not run the same thing ({names('What was run')}).")
    if "Seed" in diff:
        said.append(f"NOT COMPARABLE: the seeds differ ({names('Seed')}): not the same memory to start from.")
    if "Settings" in diff:
        said.append(f"NOT COMPARABLE unless this is what is compared: settings differ ({names('Settings')}).")
    two = two_machines(a, b)
    if "Versions of the tools" in diff and not two:
        said.append(f"NOT COMPARABLE unless this is what is compared: tools differ ({names('Versions of the tools')}).")
    if two:
        said.append("TIMES NOT COMPARABLE: two machines (times are compared between two versions on the same machine).")
        kinds = [PROCESSORS.get(str((m.get("machine") or {}).get("arch")).lower(), (m.get("machine") or {}).get("arch"))
                 for m in (a, b)]
        said.append(COUNTS_PROCESSOR.format(", ".join(map(str, kinds))) if kinds[0] != kinds[1]
                    else COUNTS_SAME if "Versions of the tools" not in diff
                    else f"{COUNTS_TOOLS} ({names('Versions of the tools')}).")
    else:
        ra, rb = ((m.get("reading") or {}).get("median_ms") for m in (a, b))
        if min((m.get("reading") or {}).get("screens") or 0 for m in (a, b)) < SCREENS:
            ra = rb = None  # too few screens read: the load is all there is to tell by
        la, lb = ((m.get("machine") or {}).get("load_start") for m in (a, b))
        if ra and rb and max(ra, rb) / min(ra, rb) >= SLOWER:
            slow = "the second" if rb > ra else "the first"
            said.append(f"TIMES NOT COMPARABLE: {slow} read a screen {max(ra, rb) / min(ra, rb):.1f} times slower "
                        f"({ra:g} ms, {rb:g} ms a screen): the machine was not in the same state. Counts still compare.")
        elif la is not None and lb is not None and abs(la - lb) >= LOAD_APART and max(la, lb) >= 1.5 * min(la, lb):
            said.append(f"TIMES DOUBTFUL: the load was {la:g} at one start and {lb:g} at the other"
                        + ("" if ra and rb else f" (no reading time over {SCREENS} screens or more to tell by)")
                        + ". Counts still compare.")
    for m, which in ((a, "the first"), (b, "the second")):
        if m.get("outcome") not in ("ok", "worse", "stopped"):
            said.append(f"Mind: {which} run's outcome is \"{m.get('outcome')}\".")
    if not said:
        said.append("Comparable: only the code differs." if set(diff) <= {"Code", "Load and reading time"} and "Code" in diff
                    else "Comparable: the same conditions." if not diff or set(diff) == {"Load and reading time"}
                    else "Comparable.")
    return said


def where(m):
    """The machine a run was made on, with its system and, when the run was held to some of its
    processors, how many."""
    w = m.get("machine") or {}
    held = f", {w['allowed']} of {w['processors']} processors" if w.get("allowed") and w["allowed"] != w.get("processors") else ""
    return f"{w.get('name')} ({w.get('os')}{held})" if w.get("name") else ""


def head(m):
    r = m.get("reading") or {}
    w = m.get("machine") or {}
    took = f"{m['seconds']} s" if m.get("seconds") is not None else "not ended"
    host = ((m.get("launch") or {}).get("from") or {}).get("host")
    return (f"{m['id']}  {m.get('kind')}  {m.get('start')}  {took}  outcome: {m.get('outcome')}\n"
            f"  code {versions_of(m)}, machine {where(m)}{f', host {host}' if host else ''}, load {short(w.get('load_start'))} to {short(w.get('load_end'))}"
            + (f", reading {r.get('median_ms')} ms a screen (median of {r.get('screens')})" if r.get("median_ms") else ", no reading time"))


def why(a, b=None):
    """One run's conditions, or what differs between two, as text."""
    if b is None:
        out = [head(a)]
        for title, read in PARTS:
            rows = {k: v for k, v in flat(read(a)).items() if v not in (None, {}, [], "")}
            if rows:
                out.append(f"\n{title}")
                out += [f"  {k}: {short(v, 110)}" for k, v in rows.items()]
        launch_ = a.get("launch") or {}
        out.append("\nLaunched")
        out.append(f"  by: {launch_.get('launcher') or 'not said'} (user {launch_.get('user')})"
                   + (f", from machine {launch_['from'].get('machine')}" if launch_.get("from") else ""))
        out.append(f"  command: {' '.join(map(str, launch_.get('argv') or ()))}")
        if a.get("error"):
            out.append(f"\nError: {a['error']}")
        if a.get("results"):
            out.append(f"\nResults: {', '.join(a['results'])}")
        return "\n".join(out)
    diff = differences(a, b)
    out = ["A  " + head(a), "B  " + head(b)]
    for title, _ in PARTS:
        if title in diff:
            out.append(f"\n{title}")
            out += [f"  {k}: {short(x)}  ->  {short(y)}" for k, x, y in diff[title]]
    same = [t for t, _ in PARTS if t not in diff]
    if same:
        out.append("\nThe same: " + ", ".join(t.lower() for t in same) + ".")
    out.append("")
    out += verdict(a, b, diff)
    return "\n".join(out)


def table(runs):
    """The runs as a table, by code version, then what was run, then machine."""
    def what(m):
        w = m.get("what") or {}
        cases = w.get("cases") or ()
        named = cases[0] if len(cases) == 1 else f"{len(cases)} cases" if cases else w.get("set") or ""
        return " ".join(str(x) for x in (m.get("kind"), w.get("size"), named) if x)

    def row(m):
        c, w, r = m.get("code") or {}, m.get("machine") or {}, m.get("reading") or {}
        # Settings that are a path (a font, a folder) or a list are named only: the table stays readable.
        measured = ", ".join(k if isinstance(v, (list, dict)) or (isinstance(v, str) and re.search(r"[/\\]", v))
                             else f"{k} {v}" for k, v in (m.get("settings") or {}).items())
        return (versions_of(m), what(m), where(m), ((m.get("launch") or {}).get("from") or {}).get("host") or "",
                c.get("branch") or "", c.get("checkout") or "",
                (m.get("start") or "")[5:16], short(w.get("load_start")), f"{r['median_ms']:g}" if r.get("median_ms") else "",
                m.get("outcome") or "", short(measured, 60), m["id"][-4:])
    heads = ("Code", "What", "Machine", "Host", "Branch", "Checkout", "Started", "Load", "Read ms", "Outcome", "Settings", "Run")
    rows = sorted((row(m) for m in runs), key=lambda r: (r[0], r[1], r[2], r[6]))
    widths = [max(len(str(x)) for x in col) for col in zip(heads, *rows)] if rows else [len(h) for h in heads]
    line = lambda cells: "  ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip()  # noqa: E731
    return "\n".join([line(heads), line(["-" * w for w in widths])] + [line(r) for r in rows])


def counts(runs, root=None):
    """Whether benches counted the same, the first run against each other one, on the cases both
    measured: every count of both versions, the times aside; or, for still runs, whether each
    still passed the same checks and was written the same. Text, and whether all agree."""
    root = Path(root or runs_folder())
    kept, out, agree = [], [], True
    if any(m.get("kind") == "still" for m in runs):
        # Still runs: each still's checks and what was written (a digest of the image), the first
        # run against each other one, on the stills both judged.
        if not all(m.get("kind") == "still" for m in runs):
            raise SystemExit("counts: still runs are compared with still runs")
        for k, m in enumerate(runs):
            try:
                kept.append(json.loads((root / m["id"] / "results.json").read_text(encoding="utf-8")))
            except (OSError, ValueError):
                raise SystemExit(f"{m['id']}: no results kept (results.json: a still run that ended)")
            w = m.get("what") or {}
            out.append(f"{chr(65 + k)}  {m['id']}  code {versions_of(m)}, {w.get('set')}, {len(kept[-1])} stills, "
                       f"seed {(m.get('seed') or {}).get('mode')}, machine {where(m)}")
        first = kept[0]
        for k, got in enumerate(kept[1:], 1):
            common = [s for s in first if s in got]
            moved, images, erased = [], 0, 0
            for still in common:
                x, y = first[still], got[still]
                said = []
                if bool(x.get("error")) != bool(y.get("error")):
                    said.append("an error on one, not on the other")
                for check in sorted(set(x.get("checked") or ()) | set(y.get("checked") or ())):
                    fx, fy = check in (x.get("fails") or {}), check in (y.get("fails") or {})
                    if fx != fy:
                        said.append(f"{check} {'fails' if fx else 'passes'} -> {'fails' if fy else 'passes'}")
                if x.get("blocks") != y.get("blocks"):
                    said.append(f"blocks {x.get('blocks')} -> {y.get('blocks')}")
                images += x.get("written") != y.get("written")
                erased += bool(x.get("erased") and y.get("erased")) and x.get("erased") != y.get("erased")
                if said:
                    moved.append(f"  {still}: " + ", ".join(said))
            agree = agree and bool(common) and not moved
            out.append(f"\n{chr(65 + k)} against A: {len(common)} stills in common, "
                       + ("none to compare." if not common else
                          ("every check and every number of blocks the same" if not moved
                           else f"{len(moved)} stills differ on a check or a number of blocks (A -> {chr(65 + k)})")
                          + (f"; the written image is not the same on {images}" if images else "; the same written image on all")
                          + (f" (the erased one on {erased})" if erased else "")
                          + ("." if not moved else ":")))
            out += moved
        return "\n".join(out), agree
    for k, m in enumerate(runs):
        try:
            got = json.loads((root / m["id"] / "counts.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit(f"{m['id']}: no counts kept (counts.json: a bench of the motion sizes, from the version "
                             f"that keeps them)")
        kept.append(got)
        out.append(f"{chr(65 + k)}  {m['id']}  {got['old']} vs {got['new']}, size {got.get('size')}, "
                   f"{len(got['rows'])} cases, machine {where(m)}")
    first = kept[0]
    for k, got in enumerate(kept[1:], 1):
        if (got["old"], got["new"], got.get("size")) != (first["old"], first["new"], first.get("size")):
            out.append(f"\n{chr(65 + k)} against A: not the same versions or size, nothing to compare.")
            agree = False
            continue
        common = [c for c in first["rows"] if c in got["rows"]]
        moved, raws = [], 0
        for case in common:
            # Raw outcomes (bench.py --raw: what the film saw, the times taken out), when both kept them
            rx, ry = (first.get("raw") or {}).get(case) or [], (got.get("raw") or {}).get(case) or []
            for role, p, q in zip((got["old"], got["new"]), rx, ry):
                if p and q:
                    raws += 1
                    if p != q:
                        moved.append(f"  {case} at {role}: the raw outcome differs, times aside (raw/ in both runs' folders)")
            for role, x, y in zip((got["old"], got["new"]), first["rows"][case], got["rows"][case]):
                if x is None or y is None:
                    if x != y:
                        moved.append(f"  {case} at {role}: failed on one, not on the other")
                    continue
                keys = [key for key in sorted(set(x) | set(y)) if key not in TIMES and x.get(key) != y.get(key)]
                if keys:
                    moved.append(f"  {case} at {role}: " + ", ".join(
                        "the panels one by one" if key == "panel_rows" else f"{key} {x.get(key)} -> {y.get(key)}"
                        for key in keys))
        agree = agree and not moved and bool(common)
        out.append(f"\n{chr(65 + k)} against A: {len(common)} cases in common, "
                   + ("every count the same (the core's milliseconds aside)" if common and not moved
                      else "none to compare" if not common
                      else f"{len(moved)} results differ (A -> {chr(65 + k)})")
                   + (f"; {raws} raw outcomes compared" if raws else "") + ("." if not moved else ":"))
        out += moved
    return "\n".join(out), agree


def main(argv=None):
    p = argparse.ArgumentParser(prog="wb", description="The workbench's runs: what happened, where, on which code.")
    p.add_argument("--runs", help="the runs' folder (data/runs by default)")
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("why", help="a run's conditions, or what differs between two runs")
    w.add_argument("run", nargs="*", help="an identifier, its end, or last, last-1... (the last run when none)")
    t = sub.add_parser("table", help="the runs, by code version, case and machine")
    t.add_argument("--kind", help="only the runs of this kind (bench, layout, server...)")
    t.add_argument("--last", type=int, help="only the last N runs")
    c = sub.add_parser("counts", help="whether benches (on several machines) counted the same, the times aside")
    c.add_argument("run", nargs="+", help="the reference run, then the runs compared with it")
    note = sub.add_parser("launch-note", help="what a launcher sends with a run made on another machine (JSON)")
    note.add_argument("launcher")
    note.add_argument("argv", nargs="*")
    a = p.parse_args(argv)
    if a.command == "launch-note":
        print(json.dumps(launch_note(a.launcher, a.argv)))
        return 0
    if a.command == "counts":
        if len(a.run) < 2:
            p.error("counts: two runs or more")
        text, agree = counts([find(r, a.runs) for r in a.run], a.runs)
        print(text)
        return 0 if agree else 1
    if a.command == "why":
        if len(a.run) > 2:
            p.error("why: one run, or two to compare")
        found = [find(r, a.runs) for r in a.run or ["last"]]
        print(why(*found))
        return 0
    runs = [m for m in manifests(a.runs) if not a.kind or m.get("kind") == a.kind]
    print(table(runs[-a.last:] if a.last else runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
