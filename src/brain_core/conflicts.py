"""Syncthing conflict files: find them, show the diff, resolve one on request.

Nothing is ever merged or resolved automatically. Whichever side loses is moved to
`.stversions/brain-resolved/`, so a wrong tap is recoverable.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .api import vault as files

log = logging.getLogger(__name__)

MARKER = ".sync-conflict-"
SKIP_DIRS = {".stversions", ".git", ".trash"}
# Syncthing: <stem>.sync-conflict-<date>-<time>-<device><ext>. Anything else after the
# marker (a hand-made test file) is accepted without date and device.
NAME = re.compile(r"^(?P<stem>.*?)\.sync-conflict-(?:(?P<date>\d{8})-(?P<time>\d{6})"
                  r"(?:-(?P<device>[A-Z0-9]+))?|[^.]*)(?P<ext>\.[^.]*)?$")
BACKUP_DIR = ".stversions/brain-resolved"


@dataclass(frozen=True)
class Conflict:
    id: str
    rel: str                  # the conflict file
    original: str             # the note it conflicts with
    device: str | None
    when: str | None


def _short(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:10]


def find(vault: Path) -> list[Conflict]:
    out = []
    for root, dirs, names in os.walk(vault, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            m = NAME.match(name) if MARKER in name else None
            full = Path(root) / name
            if not m or full.is_symlink():
                continue
            rel = full.relative_to(vault).as_posix()
            original = (full.parent / (m["stem"] + (m["ext"] or ""))).relative_to(vault).as_posix()
            when = None
            if m["date"]:
                d, t = m["date"], m["time"]
                when = f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}"
            out.append(Conflict(_short(rel.encode()), rel, original, m["device"], when))
    return out


def count(vault: Path) -> int:
    return len(find(vault))


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _rev(current: bytes | None, other: bytes) -> str:
    return _short((b"missing" if current is None else b"file" + current) + b"\0" + other)


def describe(vault: Path, c: Conflict) -> dict:
    """What /conflicts shows. `rev` pins the exact two versions the diff was made from."""
    current, other = _read(vault / c.original), (vault / c.rel).read_bytes()
    info = {"id": c.id, "rev": _rev(current, other), "file": c.rel, "path": c.original,
            "device": c.device, "when": c.when, "missing": current is None,
            "added": 0, "removed": 0, "diff": None}
    try:
        a = (current or b"").decode("utf-8").splitlines()
        b = other.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return info                                     # binary: no diff to show
    lines = list(difflib.unified_diff(a, b, "current", "conflict", n=1, lineterm=""))[2:]
    info["diff"] = "\n".join(lines)
    info["added"] = sum(1 for x in lines if x.startswith("+"))
    info["removed"] = sum(1 for x in lines if x.startswith("-"))
    return info


def _backup(vault: Path, rel: str, data: bytes) -> str:
    source = Path(rel)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    target = vault / BACKUP_DIR / source.parent / f"{source.stem}~{stamp}{source.suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target.relative_to(vault).as_posix()


def resolve(vault: Path, ident: str, rev: str, keep: str) -> dict:
    """keep='current' drops the conflict file; keep='conflict' puts it at the real path."""
    if keep not in ("current", "conflict"):
        raise ValueError("keep must be 'current' or 'conflict'")
    with files.WRITE_LOCK:
        c = next((x for x in find(vault) if x.id == ident), None)
        if c is None:
            raise files.NotFound("That conflict is already resolved")
        target = vault / c.original
        if not target.resolve().is_relative_to(vault.resolve()):
            raise files.InvalidPath("Invalid path")
        current, other = _read(target), (vault / c.rel).read_bytes()
        if _rev(current, other) != rev:
            raise files.Conflict("One of the two versions changed since you looked: run /conflicts again")
        if keep == "current":
            backup = _backup(vault, c.rel, other)
        else:
            backup = _backup(vault, c.original, current) if current is not None else None
            files._atomic_write(target, other)
        (vault / c.rel).unlink()
    commit = _commit(vault, c.original, f"resolve sync conflict: keep {keep} — {c.original}")
    log.info("Resolved %s (kept %s), %s", c.rel, keep, commit)
    return {"path": c.original, "kept": keep, "backup": backup, "commit": commit}


def _git(vault: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(vault), "-c", "user.name=brain-core", "-c", "user.email=brain-core@localhost",
         *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)


def _commit(vault: Path, rel: str, message: str) -> str:
    """Commit just this file. A failure never undoes the resolution."""
    try:
        status = _git(vault, "status", "--porcelain", "--", rel)
        if status.returncode:
            raise OSError(status.stderr.strip())
        if not status.stdout.strip():
            return "nothing to commit"                  # keeping the current side changes no file
        for args in (("add", "--", rel), ("commit", "-q", "-m", message, "--", rel)):
            done = _git(vault, *args)
            if done.returncode:
                raise OSError(done.stderr.strip() or done.stdout.strip())
        return "committed"
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("Could not commit %s: %s", rel, e)
        return "not committed (see the core log)"
