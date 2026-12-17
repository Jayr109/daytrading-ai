"""Builds clean, portable .tgz archives for deploy/push_to_server.ps1.

Windows' tar records OneDrive/NTFS folder attributes as read-only Unix modes and adds
Windows-only headers, which break extraction on Linux. This writes plain archives with
normal permissions (folders 755, files 644) instead.

    python deploy/pack.py code  <out.tgz>
    python deploy/pack.py state <state folder> <out.tgz>
"""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ["autobot", "src/data/dukascopy.py", "src/data/tv_cdp.py", "deploy",
        "requirements-autobot.txt", "README.md", ".env.example"]
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIX = (".pyc", ".log", ".pid", ".tmp")


def _clean(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(ti.name).parts
    if any(p in SKIP_DIRS for p in parts) or ti.name.endswith(SKIP_SUFFIX) or ".log." in ti.name:
        return None
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mode = 0o755 if ti.isdir() or ti.name.endswith(".sh") else 0o644
    ti.pax_headers = {}
    return ti


def pack(entries: list[tuple[Path, str]], out: Path) -> None:
    with tarfile.open(out, "w:gz", format=tarfile.GNU_FORMAT) as tf:
        for src, arc in entries:
            tf.add(src, arcname=arc, filter=_clean)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "code":
        pack([(ROOT / c, c) for c in CODE if (ROOT / c).exists()], Path(sys.argv[2]))
    elif kind == "state":
        src = Path(sys.argv[2])
        pack([(p, p.name) for p in sorted(src.iterdir())], Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
