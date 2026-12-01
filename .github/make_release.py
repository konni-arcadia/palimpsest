# SPDX-License-Identifier: AGPL-3.0-only
"""Builds the wrapper core for this system and, unless --core-only, the release's zip.

    python3 .github/make_release.py --core-only
    python3 .github/make_release.py --system macos-arm64 --version v0.1.0

The zip holds the repository as checked out (fonts included, no .git, no .github), with the
wrapper core built into core/, under one folder named palimpsest-<version>. Written to dist/.
Standard library only, so it runs before anything is installed.
"""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "core" / "palimpsest_core.c"
LEFT_OUT = {".git", ".github", "dist", ".venv", "data", "__pycache__"}


def core():
    """The wrapper core built with this system's compiler; its path."""
    if sys.platform == "darwin":
        out, cmd = "palimpsest_libretro.dylib", ["clang", "-O2", "-shared", "-fPIC"]
        libs = []
    elif sys.platform == "win32":
        out, cmd = "palimpsest_libretro.dll", ["gcc", "-O2", "-shared"]
        libs = ["-lws2_32", "-static-libgcc"]
    else:
        out, cmd = "palimpsest_libretro.so", ["gcc", "-O2", "-shared", "-fPIC"]
        libs = []
    target = ROOT / "core" / out
    subprocess.run(cmd + ["-o", str(target), str(SOURCE)] + libs, check=True)
    print(f"built {target.relative_to(ROOT)} ({target.stat().st_size} bytes)")
    return target


def zip_release(system, version):
    for font in (ROOT / "fonts").glob("*.ttf"):
        if font.read_bytes()[:30].startswith(b"version https://git-lfs"):
            sys.exit(f"{font.name} is a Git LFS pointer: check out with LFS")
    name = f"palimpsest-{version}"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    path = dist / f"{name}-{system}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = sorted(d for d in dirnames if d not in LEFT_OUT)
            for f in sorted(filenames):
                full = Path(dirpath) / f
                rel = full.relative_to(ROOT).as_posix()
                info = zipfile.ZipInfo.from_file(full, f"{name}/{rel}")
                if f in ("start.sh", "start.command"):
                    info.external_attr = (0o100755 << 16)  # runnable once unzipped, whatever this system's modes
                with open(full, "rb") as fh:
                    z.writestr(info, fh.read(), zipfile.ZIP_DEFLATED)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core-only", action="store_true")
    ap.add_argument("--system", help="the zip's system name: macos-arm64, windows-x86_64, linux-x86_64")
    ap.add_argument("--version", default="dev")
    a = ap.parse_args()
    core()
    if not a.core_only:
        if not a.system:
            ap.error("--system is needed for a zip")
        zip_release(a.system, a.version)


if __name__ == "__main__":
    main()
