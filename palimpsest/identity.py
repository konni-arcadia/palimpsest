# SPDX-License-Identifier: AGPL-3.0-only
"""Which game is running, so its seed can be found: a dump's file, or failing that its name,
resolved to one canonical game shared by its revisions, re-releases and fan translations.

The databases are RetroArch's own (`database/rdb`, built from No-Intro, Redump and others),
read as they are on the machine; nothing is downloaded. In order, cheapest first:

1. A cache keyed by the file's path, size and modification time: a disc is never read twice.
2. The dump's CRC32 (cartridges): from a zip's directory without reading the data, else from
   the file, a copier header left out.
3. The disc's serial: `SYSTEM.CNF` on PS1/PS2, the header on Saturn and Mega-CD, read from the
   first track; a few sectors, whatever the image's size.
4. The file's name, as the No-Intro and Redump sets spell it (most dumps keep it).
5. Unknown: the candidates closest by name, for a model or the player to choose from. No model
   is called here.

A wrong guess costs little (the translation memory is keyed by the text itself); only the
glossary and the notes depend on it, so every answer says how it was found.

    python identity.py PATH_OR_LABEL...      identify, with timings
"""

import json
import os
import pickle
import re
import struct
import sys
import time
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = Path(os.environ.get("PALIMPSEST_SEEDS", ROOT / "data" / "seeds"))
INDEX = SEEDS / ".index"
# No-Intro's parent/clone DATs (data/nointro/SOURCE.txt says where they come from), if there.
DATS = Path(os.environ.get("PALIMPSEST_DATS", ROOT / "data" / "nointro" / "dats"))
CACHE = SEEDS / "identity-cache.json"

# RetroArch's database folder on each platform, unless PALIMPSEST_RDB says where.
RDB_DIRS = [
    Path.home() / "Library/Application Support/RetroArch/database/rdb",
    Path.home() / ".config/retroarch/database/rdb",
    Path(os.environ.get("APPDATA", "")) / "RetroArch/database/rdb",
]

# Short names for the systems of the rdb files, used in seed ids. Others are slugged.
SYSTEMS = {
    "Nintendo - Nintendo Entertainment System": "nes",
    "Nintendo - Family Computer Disk System": "fds",
    "Nintendo - Super Nintendo Entertainment System": "snes",
    "Nintendo - Satellaview": "bsx",
    "Nintendo - Sufami Turbo": "sufami",
    "Nintendo - Game Boy": "gb",
    "Nintendo - Game Boy Color": "gbc",
    "Nintendo - Game Boy Advance": "gba",
    "Nintendo - Nintendo 64": "n64",
    "Nintendo - Nintendo DS": "nds",
    "Nintendo - Virtual Boy": "vb",
    "Sega - Master System - Mark III": "sms",
    "Sega - Game Gear": "gg",
    "Sega - SG-1000": "sg1000",
    "Sega - Mega Drive - Genesis": "md",
    "Sega - 32X": "32x",
    "Sega - Mega-CD - Sega CD": "segacd",
    "Sega - Saturn": "saturn",
    "Sega - Dreamcast": "dc",
    "NEC - PC Engine - TurboGrafx 16": "pce",
    "NEC - PC Engine SuperGrafx": "sgx",
    "NEC - PC Engine CD - TurboGrafx-CD": "pcecd",
    "NEC - PC-FX": "pcfx",
    "NEC - PC-98": "pc98",
    "NEC - PC-8001 - PC-8801": "pc88",
    "Sharp - X1": "x1",
    "Sharp - X68000": "x68k",
    "Microsoft - MSX": "msx",
    "Microsoft - MSX2": "msx2",
    "Bandai - WonderSwan": "ws",
    "Bandai - WonderSwan Color": "wsc",
    "SNK - Neo Geo Pocket": "ngp",
    "SNK - Neo Geo Pocket Color": "ngpc",
    "Sony - PlayStation": "ps1",
    "Sony - PlayStation 2": "ps2",
    "Sony - PlayStation Portable": "psp",
}

# Which databases a file's extension points to, tried in this order; others try them all.
EXTENSIONS = {
    ".nes": ["nes"], ".fds": ["fds"], ".sfc": ["snes", "bsx", "sufami"], ".smc": ["snes", "bsx", "sufami"],
    ".gb": ["gb", "gbc"], ".gbc": ["gbc", "gb"], ".gba": ["gba"], ".n64": ["n64"], ".z64": ["n64"],
    ".v64": ["n64"], ".nds": ["nds"], ".vb": ["vb"], ".sms": ["sms"], ".gg": ["gg"], ".sg": ["sg1000"],
    ".md": ["md"], ".gen": ["md"], ".smd": ["md"], ".32x": ["32x"], ".pce": ["pce", "sgx"],
    ".sgx": ["sgx"], ".ws": ["ws"], ".wsc": ["wsc"], ".ngp": ["ngp"], ".ngc": ["ngpc"],
    ".rom": ["msx", "msx2"], ".mx1": ["msx"], ".mx2": ["msx2"],
    ".d88": ["pc88", "pc98", "x1"], ".hdi": ["pc98"], ".fdi": ["pc98"], ".2d": ["x1"],
    ".cue": ["ps1", "saturn", "segacd", "pcecd", "pcfx", "dc", "ps2"], ".chd": ["ps1", "saturn", "segacd", "pcecd", "pcfx", "dc", "ps2"],
    ".ccd": ["ps1", "saturn", "segacd", "pcecd", "pcfx"], ".iso": ["ps2", "psp", "ps1", "segacd"],
    ".m3u": ["ps1", "saturn", "pcecd", "pcfx"], ".pbp": ["ps1"], ".cso": ["psp", "ps2"],
}
# Which databases a core plays, for a name with no file to go by (PALIMPSEST_CORE's file name).
CORES = {
    "mesen": ["nes", "fds"], "nestopia": ["nes", "fds"], "fceumm": ["nes", "fds"],
    "bsnes": ["snes", "bsx", "sufami"], "snes9x": ["snes", "bsx", "sufami"],
    "mgba": ["gba", "gb", "gbc"], "gambatte": ["gb", "gbc"], "sameboy": ["gb", "gbc"],
    "genesis_plus_gx": ["md", "sms", "gg", "segacd", "sg1000"], "picodrive": ["md", "32x", "sms", "segacd"],
    "mednafen_psx": ["ps1"], "mednafen_psx_hw": ["ps1"], "swanstation": ["ps1"], "pcsx_rearmed": ["ps1"],
    "mednafen_saturn": ["saturn"], "yabause": ["saturn"], "mednafen_pce_fast": ["pce", "pcecd", "sgx"],
    "mednafen_pce": ["pce", "pcecd", "sgx"], "mednafen_pcfx": ["pcfx"], "np2kai": ["pc98"],
    "quasi88": ["pc88"], "x1": ["x1"], "bluemsx": ["msx", "msx2"], "fmsx": ["msx", "msx2"],
    "mednafen_wswan": ["ws", "wsc"], "mednafen_ngp": ["ngp", "ngpc"], "pcsx2": ["ps2"], "flycast": ["dc"],
}
DISCS = {".cue", ".chd", ".ccd", ".iso", ".m3u", ".pbp", ".cso", ".bin", ".img"}

# A dump's tags: language, revision, re-release, fan translation, hack; none changes the game.
TAG = re.compile(r"\s*[(\[][^)\]]*[)\]]")
TRANSLATION = re.compile(r"\[T-?([A-Za-z]{2,3})\b")
DISC = re.compile(r"\((?:Disc|Disk) (\d+)", re.I)


@dataclass
class Identity:
    id: str                       # the seed's folder: system/slug, shared by every version
    title: str                    # the canonical title, tags left out
    system: str
    how: str                      # crc, serial, name, cache, unknown
    confidence: float             # 1.0 exact hash; name matches less; 0 unknown
    dump: str = ""                # the dump's full name in the database
    region: str = ""
    serial: str = ""
    crc: str = ""
    disc: int = 0
    translated: str = ""          # a fan translation's language, its Japanese text gone
    family: str = ""              # No-Intro's parent of the dump (another region, a revision), whose title names the seed
    candidates: list = field(default_factory=list)  # when unknown: closest names
    seconds: float = 0.0


def rdb_dir():
    if os.environ.get("PALIMPSEST_RDB"):
        return Path(os.environ["PALIMPSEST_RDB"])
    return next((d for d in RDB_DIRS if d.is_dir()), None)


# ---- RetroArch's rdb: a magic, then one msgpack map per entry ------------------------------

def _unpack(b, i):
    t = b[i]
    i += 1
    if t <= 0x7F:
        return t, i
    if t >= 0xE0:
        return t - 256, i
    if 0x80 <= t <= 0x8F:
        return _map(b, i, t & 15)
    if 0x90 <= t <= 0x9F:
        return _array(b, i, t & 15)
    if 0xA0 <= t <= 0xBF:
        n = t & 31
        return b[i:i + n].decode("utf-8", "replace"), i + n
    if t == 0xC0:
        return None, i
    if t in (0xC2, 0xC3):
        return t == 0xC3, i
    width = {0xC4: 1, 0xC5: 2, 0xC6: 4, 0xD9: 1, 0xDA: 2, 0xDB: 4, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8,
             0xD0: 1, 0xD1: 2, 0xD2: 4, 0xD3: 8, 0xDC: 2, 0xDD: 4, 0xDE: 2, 0xDF: 4}.get(t)
    if width is None:
        raise ValueError(f"msgpack type {t:#x}")
    n = int.from_bytes(b[i:i + width], "big", signed=0xD0 <= t <= 0xD3)
    i += width
    if t in (0xC4, 0xC5, 0xC6):
        return bytes(b[i:i + n]), i + n
    if t in (0xD9, 0xDA, 0xDB):
        return b[i:i + n].decode("utf-8", "replace"), i + n
    if t in (0xDC, 0xDD):
        return _array(b, i, n)
    if t in (0xDE, 0xDF):
        return _map(b, i, n)
    return n, i


def _map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = _unpack(b, i)
        out[k], i = _unpack(b, i)
    return out, i


def _array(b, i, n):
    out = []
    for _ in range(n):
        v, i = _unpack(b, i)
        out.append(v)
    return out, i


def read_rdb(path):
    b = path.read_bytes()
    if not b.startswith(b"RARCHDB"):
        return
    i = 16
    while i < len(b):
        entry, i = _unpack(b, i)
        if not isinstance(entry, dict):
            return
        yield entry


def squash(name):
    """A name compared without case, punctuation or tags' brackets: RetroArch's label turns
    every other character into '_'."""
    return re.sub(r"[^0-9a-z]+", "", name.lower())


def base_title(name):
    return TAG.sub("", name).strip()


def system_of(stem):
    return SYSTEMS.get(stem) or squash(stem)


class Databases:
    """The rdb files, indexed once per file (by CRC, serial and name) and kept in data/seeds/.index,
    rebuilt when RetroArch updates the file."""

    def __init__(self, folder=None):
        self.folder = folder or rdb_dir()
        self.files = {}
        if self.folder and self.folder.is_dir():
            for p in sorted(self.folder.glob("*.rdb")):
                self.files[system_of(p.stem)] = p
        self.loaded = {}

    def index(self, system):
        if system in self.loaded:
            return self.loaded[system]
        path = self.files[system]
        st = path.stat()
        cached = INDEX / f"{system}.pkl"
        if cached.exists():
            try:
                with open(cached, "rb") as f:
                    stamp, idx = pickle.load(f)
                if stamp == (st.st_size, st.st_mtime_ns):
                    self.loaded[system] = idx
                    return idx
            except Exception:
                pass
        by_crc, by_serial, by_name, by_title = {}, {}, {}, {}
        for e in read_rdb(path):
            name = e.get("name") or e.get("rom_name") or ""
            entry = {"name": name, "region": e.get("region", ""), "rom": e.get("rom_name", "")}
            serial = e.get("serial")
            if isinstance(serial, bytes):
                serial = serial.decode("latin-1", "replace")
            entry["serial"] = serial or ""
            crc = e.get("crc")
            if isinstance(crc, bytes) and len(crc) == 4:
                entry["crc"] = crc.hex()
                by_crc.setdefault(crc.hex(), entry)
            if entry["serial"]:
                by_serial.setdefault(norm_serial(entry["serial"]), []).append(entry)
            for key in {squash(name), squash(Path(entry["rom"]).stem)} - {""}:
                by_name.setdefault(key, entry)
            if not TRANSLATION.search(name):
                by_title.setdefault(squash(base_title(name)), []).append(entry)
        idx = {"crc": by_crc, "serial": by_serial, "name": by_name, "title": by_title}
        INDEX.mkdir(parents=True, exist_ok=True)
        with open(cached, "wb") as f:
            pickle.dump(((st.st_size, st.st_mtime_ns), idx), f)
        self.loaded[system] = idx
        return idx

    def order(self, ext, hint=()):
        """Every database, those the core and the extension point to first."""
        first = [s for s in [*hint, *EXTENSIONS.get(ext, [])] if s in self.files]
        first = list(dict.fromkeys(first))
        return first + [s for s in self.files if s not in first]

    def hinted(self, ext, hint=()):
        """Only the databases the core or the extension point to."""
        return list(dict.fromkeys(s for s in [*hint, *EXTENSIONS.get(ext, [])] if s in self.files))


def norm_serial(s):
    """SLPS_011.60 (SYSTEM.CNF), SLPS-01160 (Redump) and SLPS01160 are one serial."""
    return re.sub(r"[^0-9A-Z]", "", s.upper())


# ---- reading a dump -----------------------------------------------------------------------

def split_archive(path):
    """RetroArch names a file inside an archive `archive.zip#inner.ext`."""
    s = str(path)
    if "#" in s:
        outer, inner = s.split("#", 1)
        if Path(outer).is_file():
            return Path(outer), inner
    return Path(s), None


def cartridge_crcs(path, inner=None):
    """The CRC32s a cartridge may be listed under: the whole file, and without a copier
    header (512 bytes on SNES and others, 16 for an iNES header) when it has one."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            if inner:
                infos = [i for i in infos if i.filename == inner] or infos
            info = max(infos, key=lambda i: i.file_size)
            crcs = [f"{info.CRC:08x}"]
            if header_size(info.filename, info.file_size):
                data = z.read(info)
                crcs.append(f"{zlib.crc32(data[header_size(info.filename, len(data)):]):08x}")
            return crcs, Path(info.filename).suffix.lower()
    data = path.read_bytes()
    crcs = [f"{zlib.crc32(data):08x}"]
    skip = header_size(path.name, len(data))
    if skip:
        crcs.append(f"{zlib.crc32(data[skip:]):08x}")
    return crcs, path.suffix.lower()


def header_size(name, size):
    if name.lower().endswith(".nes"):
        return 16
    return 512 if size % 1024 == 512 else 0


def first_track(path):
    """(data file, sector size, data offset in a sector) of a disc image's first track; None
    for a format read here no further (chd, pbp, cso: compressed)."""
    ext = path.suffix.lower()
    if ext == ".m3u":
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return first_track(path.parent / line)
        return None
    if ext == ".cue":
        text = path.read_text(errors="replace")
        m = re.search(r'FILE\s+"?([^"\n]+?)"?\s+(BINARY|MOTOROLA|WAVE)', text, re.I)
        mode = re.search(r"TRACK\s+\d+\s+(MODE[12]/(\d+)|AUDIO)", text, re.I)
        if not m:
            return None
        size = int(mode.group(2)) if mode and mode.group(2) else 2352
        return path.parent / m.group(1), size, sector_offset(text, size)
    if ext == ".ccd":
        img = path.with_suffix(".img")
        return (img, 2352, 16) if img.exists() else None
    if ext == ".iso":
        return path, 2048, 0
    if ext in (".bin", ".img"):
        return path, 2352, 16
    return None


def sector_offset(cue, size):
    if size == 2048:
        return 0
    return 24 if re.search(r"MODE2/", cue, re.I) else 16


def read_sector(track, lba, count=1):
    path, size, offset = track
    out = b""
    with open(path, "rb") as f:
        for n in range(lba, lba + count):
            f.seek(n * size)
            raw = f.read(size)
            if size == 2352 and raw[:12] == b"\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00":
                off = 24 if raw[15] == 2 else 16
            else:
                off = offset
            out += raw[off:off + 2048]
    return out


def iso_file(track, name):
    """A file's bytes from the root directory of an ISO 9660 track (at most 64 KiB)."""
    pvd = read_sector(track, 16)
    if pvd[1:6] != b"CD001":
        return None
    root = pvd[156:190]
    lba, length = struct.unpack_from("<I", root, 2)[0], struct.unpack_from("<I", root, 10)[0]
    data = read_sector(track, lba, max(1, min(length // 2048, 16)))
    i = 0
    while i < len(data):
        n = data[i]
        if n == 0:
            i = (i // 2048 + 1) * 2048
            continue
        flen = data[i + 32]
        fname = data[i + 33:i + 33 + flen].decode("latin-1").split(";")[0]
        if fname.upper() == name:
            flba, fsize = struct.unpack_from("<I", data, i + 2)[0], struct.unpack_from("<I", data, i + 10)[0]
            return read_sector(track, flba, max(1, min((fsize + 2047) // 2048, 32)))[:fsize]
        i += n
    return None


def disc_serial(path):
    """(serial, system hint) read from the disc's first track, or (None, None)."""
    track = first_track(path)
    if not track or not track[0].exists():
        return None, None
    head = read_sector(track, 0)
    if head.startswith(b"SEGA SEGASATURN"):
        return head[0x20:0x2A].decode("latin-1").strip(), "saturn"
    if head.startswith((b"SEGADISCSYSTEM", b"SEGA CD", b"SEGA MEGA")):
        m = re.search(r"[A-Z]{1,4}-?\d{4,6}", head[0x180:0x18E].decode("latin-1"))  # "GM T-51014 -01"
        return (m.group(0) if m else None), "segacd"
    cnf = iso_file(track, "SYSTEM.CNF")
    if cnf:
        m = re.search(rb"BOOT2?\s*=\s*cdrom0?:\\?([A-Z]{4}[_-]?\d{3}\.?\d{2})", cnf, re.I)
        if m:
            return m.group(1).decode(), "ps2" if b"BOOT2" in cnf.upper() else "ps1"
    return None, None


# ---- the answer ---------------------------------------------------------------------------

def seed_id(system, name):
    slug = re.sub(r"[^0-9a-z]+", "-", base_title(name).lower()).strip("-")
    return f"{system}/{slug}"


# Disc systems: Redump has no parent/clone groups; their links are kept in data/seeds/disc-families.json.
DISC_SYSTEMS = {"ps1", "ps2", "psp", "saturn", "segacd", "pcecd", "pcfx", "dc"}
DISC_FAMILIES = SEEDS / "disc-families.json"

# No-Intro's names where RetroArch's differ.
DAT_SYSTEMS = {"NEC - PC Engine - TurboGrafx-16": "pce", "SNK - NeoGeo Pocket": "ngp", "SNK - NeoGeo Pocket Color": "ngpc",
               "Sega - SG-1000 - SC-3000": "sg1000"}


class Families:
    """No-Intro's parent/clone groups: a dump's parent, whose title names the seed shared by every
    region and revision of the game (a Japanese release under its renumbered US title).
    Read from the DATs of a system the first time it is asked, kept in data/seeds/.index."""

    GAME = re.compile(r'<game\s+name="([^"]+)"(?:[^>]*?\scloneof="([^"]+)")?')

    def __init__(self, folder=DATS):
        self.files = {}
        if folder.is_dir():
            for p in sorted(folder.glob("*.dat")):
                stem = re.sub(r"\s*\(Parent-Clone\).*$", "", p.name)
                stem = re.sub(r"\s*\((?:Headered|Headerless|Decrypted|BigEndian|FDS|QD)\)$", "", stem)
                system = SYSTEMS.get(stem) or DAT_SYSTEMS.get(stem)
                if system:
                    self.files.setdefault(system, []).append(p)
        self.loaded = {}

    def parents(self, system):
        if system in self.loaded:
            return self.loaded[system]
        files = self.files.get(system, [])
        stamp = [(p.name, p.stat().st_size) for p in files]
        cached = INDEX / f"{system}.families.pkl"
        if cached.exists():
            try:
                with open(cached, "rb") as f:
                    got, out = pickle.load(f)
                if got == stamp:
                    self.loaded[system] = out
                    return out
            except Exception:
                pass
        out = {}
        for p in files:
            for name, parent in self.GAME.findall(p.read_text(encoding="utf-8", errors="replace")):
                out.setdefault(squash(name), parent or name)
        INDEX.mkdir(parents=True, exist_ok=True)
        with open(cached, "wb") as f:
            pickle.dump((stamp, out), f)
        self.loaded[system] = out
        return out

    def parent(self, system, name):
        """The parent's name, or "" when the DATs do not list the dump (a fan translation). A
        disc's from the links kept for discs (`link`), by its title."""
        if system in DISC_SYSTEMS:
            got = discs().get(system, {}).get(squash(base_title(name)))
            return (got or {}).get("family") or ""
        if system not in self.files:
            return ""
        return self.parents(system).get(squash(name), "")


def discs():
    """{system: {title squashed: {"family", "source"}}}: the Western title of disc games, filled
    by a subagent for games already known and by one model call for each new one (seed.py)."""
    if DISC_FAMILIES.exists():
        try:
            return json.loads(DISC_FAMILIES.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def link(system, title, family, source):
    """Keeps a disc game's Western title ("" when it has none: asked once all the same)."""
    known = discs()
    known.setdefault(system, {})[squash(title)] = {"title": title, "family": family, "source": source}
    DISC_FAMILIES.parent.mkdir(parents=True, exist_ok=True)
    DISC_FAMILIES.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")


def linked(system, title):
    """Whether a disc game's Western title was looked for already (found or not)."""
    return squash(title) in discs().get(system, {})


def from_entry(system, entry, how, confidence, family="", **extra):
    name = entry["name"]
    m = TRANSLATION.search(name)
    disc = DISC.search(name)
    return Identity(id=seed_id(system, family or name), family=base_title(family) if family else "", title=base_title(name), system=system, how=how,
                    confidence=confidence, dump=name, region=entry.get("region", ""),
                    serial=entry.get("serial", ""), crc=entry.get("crc", ""),
                    disc=int(disc.group(1)) if disc else 0, translated=m.group(1) if m else "", **extra)


class Identifier:
    def __init__(self, databases=None, families=None):
        self.db = databases or Databases()
        self.families = families or Families()
        self.cache = {}
        if CACHE.exists():
            try:
                self.cache = json.loads(CACHE.read_text())
            except ValueError:
                self.cache = {}

    def _entry(self, system, entry, how, confidence):
        """The identity of a database entry, named after its No-Intro parent when the DATs list
        it (a fan translation by its game's name, the tag left out)."""
        name = re.sub(r"\s*\[[^\]]*[\])]", "", entry["name"]) if TRANSLATION.search(entry["name"]) else entry["name"]
        return from_entry(system, entry, how, confidence, family=self.families.parent(system, name))

    def identify(self, path=None, label=None, core=None):
        """The game of a dump's `path` (RetroArch's content path, `archive#inner` allowed),
        else of `label` (a file name, or RetroArch's `system__name` label). `core`: the
        libretro core's name (bsnes, mgba...), which narrows the databases."""
        t0 = time.perf_counter()
        hint = CORES.get(re.sub(r"_libretro.*$", "", Path(core).name), []) if core else []
        found = None
        if path:
            found = self._from_file(path, hint)
        if not found:
            name = label or (Path(split_archive(path)[0]).stem if path else "")
            name = name.split("__", 1)[1] if "__" in name else name
            ext = Path(split_archive(path)[0]).suffix.lower() if path else ""
            found = self._from_name(name, ext, hint)
        found.seconds = time.perf_counter() - t0
        return found

    def _from_file(self, path, hint=()):
        outer, inner = split_archive(path)
        if not outer.is_file():
            return None
        if outer.suffix.lower() == ".m3u":  # a playlist of discs or disks: its first one
            for line in outer.read_text(errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    return self._from_file(outer.parent / line, hint)
            return None
        st = outer.stat()
        key = str(outer.resolve()) + (f"#{inner}" if inner else "")
        hit = self.cache.get(key)
        if hit and hit["stamp"] == [st.st_size, st.st_mtime_ns]:
            ident = Identity(**hit["identity"])
            ident.how = f"cache ({ident.how})"
            return ident
        ext = (Path(inner).suffix if inner else outer.suffix).lower()
        ident = None
        if ext in DISCS or (ext not in EXTENSIONS and st.st_size > 64 << 20):
            ident = self._from_disc(outer, ext, hint)
        elif st.st_size <= 256 << 20:
            crcs, ext = cartridge_crcs(outer, inner)
            ident = self._from_crcs(crcs, ext, hint)
        if ident:
            self.cache[key] = {"stamp": [st.st_size, st.st_mtime_ns], "identity": asdict(ident)}
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1))
        return ident

    def _from_crcs(self, crcs, ext, hint, how="crc"):
        for system in self.db.order(ext, hint):
            idx = self.db.index(system)["crc"]
            entry = next((idx[c] for c in crcs if c in idx), None)
            if entry:
                return self._entry(system, entry, how, 1.0)
        return None

    def _from_disc(self, outer, ext, hint):
        """By the serial; else by the CRC of a first track small enough to read (Mega-CD, PC
        Engine CD and PC-FX keep their data in a short first track; Redump lists its CRC)."""
        ident = None
        serial, found_on = disc_serial(outer)
        if serial:
            key_s = norm_serial(serial)
            for system in self.db.order(ext, [found_on, *hint] if found_on else hint):
                entries = self.db.index(system)["serial"].get(key_s)
                if entries:
                    best = self._prefer(entries, outer.stem)
                    ident = self._entry(system, best, "serial", 0.95)
                    ident.serial = serial
                    break
        if not ident:
            track = first_track(outer)
            if track and track[0].exists() and track[0].stat().st_size <= 64 << 20:
                crc = f"{zlib.crc32(track[0].read_bytes()):08x}"
                ident = self._from_crcs([crc], ext, hint, "track crc")
        return ident

    @staticmethod
    def _prefer(entries, stem):
        """Of the entries sharing a serial (a game's discs, its re-releases), the one whose name
        is closest to the file's."""
        want = squash(stem)
        return max(entries, key=lambda e: (squash(e["name"]) == want, _common(squash(e["name"]), want)))

    def _from_name(self, name, ext="", hint=()):
        key = squash(name)
        hinted = self.db.hinted(ext, hint)
        if key:
            # The dump's exact name: in the databases the core or extension point to, else any.
            for system in hinted or self.db.order(ext):
                entry = self.db.index(system)["name"].get(key)
                if entry:
                    return self._entry(system, entry, "name", 0.9 if hinted else 0.7)
            # The title alone, its tags left out (another revision, a set's own tags): only
            # where the system is known, and only when one game has that title there.
            title = squash(base_title(name))
            for system in hinted:
                entries = self.db.index(system)["title"].get(title)
                if entries and len({base_title(e["name"]) for e in entries}) == 1:
                    return self._entry(system, self._prefer(entries, name), "title", 0.8)
        return Identity(id="", title=name, system="", how="unknown", confidence=0.0,
                        candidates=self.candidates(name, hinted))

    def candidates(self, name, systems, n=5):
        """Database titles sharing the most words with `name`, for whoever decides (a model, the
        player); only in the databases the core or the extension point to."""
        words = set(re.findall(r"[0-9a-z]+", base_title(name).lower())) - {"the", "no", "of"}
        scored = []
        for system in systems if words else ():
            for entries in self.db.index(system)["title"].values():
                title = base_title(entries[0]["name"])
                have = set(re.findall(r"[0-9a-z]+", title.lower()))
                score = len(words & have) / len(words | have) if have else 0
                if score > 0.3:
                    scored.append((score, system, title))
        scored.sort(reverse=True)
        return [{"system": s, "title": t, "score": round(sc, 2)} for sc, s, t in scored[:n]]


def _common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


if __name__ == "__main__":
    ider = Identifier()
    for arg in sys.argv[1:]:
        is_path = Path(split_archive(arg)[0]).exists()
        ident = ider.identify(path=arg if is_path else None, label=None if is_path else arg,
                              core=os.environ.get("PALIMPSEST_CORE"))
        print(json.dumps(asdict(ident), ensure_ascii=False))
