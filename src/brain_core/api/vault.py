"""Filesystem access to the vault: path containment and safe writes.

Every route takes a vault-relative path from the client. This module is the
one place where a bug is a *security* bug — keep it small and tested.
"""

from __future__ import annotations

import hashlib
import os
import threading
from datetime import datetime
from pathlib import Path

from ..search.indexer import ATTACHMENT_EXT
from ..search.todos import TODO

# One writer at a time inside this process (single uvicorn worker).
WRITE_LOCK = threading.Lock()


class InvalidPath(ValueError):
    """Path escapes the vault or is malformed → 400."""


class NotFound(LookupError):
    """Path is inside the vault but not an existing file of the right kind → 404."""


class Conflict(RuntimeError):
    """The file changed since the client read it → 409."""


def _contained(vault: Path, rel: str) -> Path:
    if not rel or "\x00" in rel:
        raise InvalidPath("Invalid path")
    try:
        # .resolve() BEFORE the containment check, so symlinks that point
        # outside the vault are caught too.
        p = (vault / rel).resolve()
    except (OSError, ValueError, RuntimeError) as e:
        raise InvalidPath("Invalid path") from e
    if not p.is_relative_to(vault) or p == vault:   # blocks ../, absolute paths, symlink escapes
        raise InvalidPath("Invalid path")
    if any(part.startswith(".") for part in p.relative_to(vault).parts):
        raise InvalidPath("Invalid path")           # .obsidian, .git, .stversions, dotfiles
    return p


def safe_path(vault: Path, rel: str) -> Path:
    """Existing markdown note inside the vault."""
    p = _contained(vault, rel)
    if p.suffix.lower() != ".md" or not p.is_file():
        raise NotFound("Not found")
    return p


def safe_new_path(vault: Path, rel: str) -> Path:
    """Markdown path inside the vault that may not exist yet."""
    p = _contained(vault, rel)
    if p.suffix.lower() != ".md" or (p.exists() and not p.is_file()):
        raise InvalidPath("Invalid path")
    return p


def safe_media_path(vault: Path, rel: str) -> Path:
    """Existing attachment (image, pdf, audio…) inside the vault."""
    p = _contained(vault, rel)
    if p.suffix.lower().lstrip(".") not in ATTACHMENT_EXT or not p.is_file():
        raise NotFound("Not found")
    return p


def rel_of(vault: Path, p: Path) -> str:
    return p.relative_to(vault).as_posix()


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_note(p: Path) -> tuple[str, str]:
    """(text, content_hash). The hash covers the exact bytes on disk."""
    raw = p.read_bytes()
    return raw.decode("utf-8", errors="replace"), hashlib.sha256(raw).hexdigest()


def _atomic_write(p: Path, data: bytes) -> None:
    # Write-to-temp-then-rename: Syncthing and the indexer never observe a
    # half-written note. The temp file isn't *.md, so the indexer ignores it.
    tmp = p.with_name(f".{p.name}.brain-tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if p.exists():
            try:
                os.chmod(tmp, p.stat().st_mode)
            except OSError:
                pass
        os.replace(tmp, p)                  # atomic on the same filesystem
    finally:
        tmp.unlink(missing_ok=True)


def save_note(p: Path, body: str, expected_hash: str) -> str:
    """Full-body save guarded by content hash. Returns the new hash.

    Browsers submit <textarea> values with CRLF line endings; if the file on
    disk uses LF, keep it LF so a one-character fix isn't a whole-file diff.
    """
    with WRITE_LOCK:
        current = p.read_bytes()
        if hashlib.sha256(current).hexdigest() != expected_hash:
            raise Conflict("Note changed since you opened it — reload and reapply.")
        if b"\r\n" not in current:
            body = body.replace("\r\n", "\n")
        data = body.encode("utf-8")
        _atomic_write(p, data)
        return hashlib.sha256(data).hexdigest()


def append_line(p: Path, text: str, now: datetime | None = None,
                header: str | None = None) -> str:
    """Append a timestamped bullet. Creates the file (with `header`) if missing.

    Append-mode write rather than read-modify-write: there is no full-body
    round trip, so there is nothing a concurrent Syncthing update can lose.
    """
    now = now or datetime.now().astimezone()
    line = " ".join(text.split())               # one line, no smuggled newlines
    if not line:
        raise ValueError("Nothing to append")
    entry = f"- {now:%H:%M} {line}\n"
    with WRITE_LOCK:
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(p, ((header or "") + entry).encode("utf-8"))
            return entry
        with open(p, "rb+") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(entry.encode("utf-8"))
    return entry


def tick_task(p: Path, line: int, text: str, expected_hash: str) -> None:
    """Turn `[ ]` into `[x]` on one line, only if the file is exactly the one that was indexed."""
    with WRITE_LOCK:
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise Conflict("Note changed since it was indexed, try again in a few seconds.")
        lines = raw.decode("utf-8", errors="surrogateescape").splitlines(keepends=True)
        current = lines[line - 1] if 0 < line <= len(lines) else ""
        m = TODO.match(current.lstrip("\ufeff").rstrip("\r\n"))
        if not m or m.group(1) != " " or m.group(2).strip() != text:
            raise Conflict("That line is no longer the same open task.")
        lines[line - 1] = current.replace("[ ]", "[x]", 1)
        _atomic_write(p, "".join(lines).encode("utf-8", errors="surrogateescape"))


def daily_header(now: datetime, title: str) -> str:
    """Frontmatter for a new daily note, following the vault's contract."""
    return (
        "---\n"
        f"title: {title}\n"
        "type: log\n"
        "lang: it\n"
        "aliases: []\n"
        "tags: [type/log]\n"
        f"created: {now:%Y-%m-%d}\n"
        "status: active\n"
        "---\n\n"
        f"# {title}\n\n"
    )
