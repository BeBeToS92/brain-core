"""Vault → notes / chunks / links / vectors, incremental by mtime and content hash.

This module owns the only read-write connection to brain.db. It reads the vault and
never writes it. The embedding model is injected, so tests run without it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import yaml
from sqlite_vec import serialize_float32

from . import db, todos
from .embed import Embedder, embed_text, worth_embedding

log = logging.getLogger(__name__)

FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
WIKILINK = re.compile(r"(!?)\[\[([^\]|#]+)(?:#([^\]|]*))?(?:\|([^\]]*))?\]\]")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
CONFLICT = ".sync-conflict-"

MAX_CHARS = 800           # ~200 tokens: an embedding averages its whole window into one point
OVERLAP = 120             # ~15%
EMBED_BATCH = 16
SENTENCE_END = re.compile(r"[.!?…](?=\s)|\n[ \t]*(?=\n)")

# Link targets with these extensions are attachments, not notes: they are
# rendered as embeds and kept out of the links table (they'd all look broken).
ATTACHMENT_EXT = {
    "png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "avif", "heic",
    "pdf", "mp3", "m4a", "ogg", "opus", "wav", "flac", "webm", "mp4", "mov", "mkv",
    "canvas", "excalidraw", "base", "csv", "xlsx", "docx", "pptx", "zip",
}
IMAGE_EXT = {"png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "avif"}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse(text: str) -> tuple[dict, str]:
    """Split YAML frontmatter from body. A malformed note must still be searchable."""
    text = text.lstrip("﻿")
    m = FRONTMATTER.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end():]


def _headings_and_lines(body: str) -> Iterator[tuple[str | None, str]]:
    """Yield (heading, None) at each heading and (None, line) for content.

    Fence-aware: `# comment` inside a code block is not a heading.
    """
    in_fence = False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            yield None, line
            continue
        if not in_fence:
            h = HEADING.match(line)
            if h:
                yield h.group(2).strip(), None
                continue
        yield None, line


def _cut(text: str, lo: int, hi: int) -> int:
    """Where to end a window: after the last sentence or paragraph, else on whitespace."""
    last = None
    for last in SENTENCE_END.finditer(text, lo, hi):
        pass
    if last:
        return last.end()
    ws = max(text.rfind(" ", lo, hi), text.rfind("\n", lo, hi))
    return ws if ws > lo else hi


def _windows(text: str) -> Iterator[str]:
    """Window a long section into ~MAX_CHARS pieces with OVERLAP."""
    n, start = len(text), 0
    while start < n:
        end = min(start + MAX_CHARS, n)
        if end < n:
            end = _cut(text, start + MAX_CHARS // 2, end)
        piece = text[start:end].strip()
        if piece:
            yield piece
        if end >= n:
            break
        nxt = end - OVERLAP
        ws = text.find(" ", nxt, end)
        start = ws + 1 if ws != -1 else nxt


def chunk(body: str) -> Iterator[tuple[str | None, str]]:
    """Split on headings, then window long sections. Yields (heading, text)."""
    sections: list[tuple[str | None, str]] = []
    heading: str | None = None
    buf: list[str] = []
    for new_heading, line in _headings_and_lines(body):
        if line is None:
            sections.append((heading, "\n".join(buf).strip()))
            heading, buf = new_heading, []
        else:
            buf.append(line)
    sections.append((heading, "\n".join(buf).strip()))

    for h, text in sections:
        if not text:
            continue
        if len(text) <= MAX_CHARS:
            yield h, text
        else:
            for piece in _windows(text):
                yield h, piece


def _strip_code(body: str) -> str:
    """Remove fenced blocks and inline code so example links aren't indexed as links."""
    out, in_fence = [], False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(re.sub(r"`[^`\n]*`", "", line))
    return "\n".join(out)


def clean_target(target: str) -> str:
    # `\|` is how Obsidian escapes the alias pipe inside tables.
    return target.strip().rstrip("\\").strip()


def is_attachment(target: str) -> bool:
    _, dot, ext = target.rpartition(".")
    return bool(dot) and ext.lower() in ATTACHMENT_EXT


def extract_links(body: str) -> list[str]:
    """Raw wikilink targets to other notes, in order, de-duplicated."""
    seen: dict[str, None] = {}
    for m in WIKILINK.finditer(_strip_code(body)):
        target = clean_target(m.group(2))
        if target and not is_attachment(target):
            seen.setdefault(target, None)
    return list(seen)


def note_title(meta: dict, path: str) -> str:
    title = meta.get("title")
    if title:
        return str(title).strip()
    aliases = meta.get("aliases")
    if isinstance(aliases, list) and aliases and aliases[0]:
        return str(aliases[0]).strip()
    if isinstance(aliases, str) and aliases.strip():
        return aliases.strip()
    return Path(path).stem


def note_tags(meta: dict) -> list[str]:
    raw = meta.get("tags") or []
    if isinstance(raw, str):
        raw = re.split(r"[,\s]+", raw)
    if not isinstance(raw, list):
        raw = [raw]
    return [str(t).strip().lstrip("#") for t in raw if t is not None and str(t).strip().lstrip("#")]


def _scalar(value) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


# ---------------------------------------------------------------------------
# Link resolution — mirrors Obsidian: full path, then unique (suffix) match
# ---------------------------------------------------------------------------

class Resolver:
    def __init__(self, note_paths, attachment_paths=()):
        self.notes = set(note_paths)
        self._by_key = {p[:-3].lower(): p for p in self.notes}
        self._by_name: dict[str, list[str]] = defaultdict(list)
        for p in self.notes:
            self._by_name[p[:-3].rsplit("/", 1)[-1].lower()].append(p)

        self.attachments = set(attachment_paths)
        self._att_by_key = {p.lower(): p for p in self.attachments}
        self._att_by_name: dict[str, list[str]] = defaultdict(list)
        for p in self.attachments:
            self._att_by_name[p.rsplit("/", 1)[-1].lower()].append(p)

    @staticmethod
    def _norm(target: str) -> str:
        return clean_target(target).replace("\\", "/").lstrip("/").removeprefix("./")

    def resolve(self, target: str) -> str | None:
        """Wikilink target → vault-relative note path, or None if missing/ambiguous."""
        t = self._norm(target)
        if t.lower().endswith(".md"):
            t = t[:-3]
        key = t.lower()
        if not key:
            return None
        if key in self._by_key:
            return self._by_key[key]
        candidates = self._by_name.get(key.rsplit("/", 1)[-1], [])
        if "/" in key:
            candidates = [p for p in candidates if p[:-3].lower().endswith("/" + key)]
        return candidates[0] if len(candidates) == 1 else None

    def resolve_media(self, target: str, from_note: str | None = None) -> str | None:
        """Embed / image target → vault-relative attachment path."""
        t = self._norm(target)
        key = t.lower()
        if not key:
            return None
        if key in self._att_by_key:
            return self._att_by_key[key]
        if from_note and "/" in from_note:
            rel = os.path.normpath(from_note.rsplit("/", 1)[0] + "/" + t).replace("\\", "/").lower()
            if rel in self._att_by_key:
                return self._att_by_key[rel]
        candidates = self._att_by_name.get(key.rsplit("/", 1)[-1], [])
        if "/" in key:
            candidates = [p for p in candidates if p.lower().endswith("/" + key)]
        return candidates[0] if len(candidates) == 1 else None


# ---------------------------------------------------------------------------
# Vault walking
# ---------------------------------------------------------------------------

def is_excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    """Hidden path components, conflict files, and configured folder prefixes."""
    parts = rel.split("/")
    if any(p.startswith(".") for p in parts):
        return True
    if CONFLICT in parts[-1]:
        return True
    return any(rel == e or rel.startswith(e + "/") for e in exclude)


def iter_vault(vault: Path, exclude: tuple[str, ...]) -> Iterator[str]:
    """Yield vault-relative POSIX paths of every non-excluded file."""
    for root, dirs, files in os.walk(vault, followlinks=False):
        rel_root = Path(root).relative_to(vault).as_posix()
        rel_root = "" if rel_root == "." else rel_root + "/"
        dirs[:] = sorted(d for d in dirs if not is_excluded(rel_root + d, exclude))
        for name in sorted(files):
            rel = rel_root + name
            if not is_excluded(rel, exclude):
                yield rel


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------

@dataclass
class ScanStats:
    at: str = ""
    duration_ms: int = 0
    notes: int = 0
    changed: int = 0
    deleted: int = 0
    errors: int = 0
    full: bool = False


@dataclass
class Indexer:
    vault: Path
    db_path: Path
    exclude: tuple[str, ...] = ("Templates",)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    resolver: Resolver = field(default_factory=lambda: Resolver(()), repr=False)
    last: ScanStats | None = None
    embedder: Embedder | None = None              # None = keyword index only

    def __post_init__(self) -> None:
        self.vault = Path(self.vault).resolve()
        con = db.connect(self.db_path)
        try:
            db.init(con)
            if self.embedder and db.use_model(con, self.embedder.name, self.embedder.dim):
                log.info("Embedding model is now %s: all chunks will be embedded", self.embedder.name)
            # Seed the resolver so rendering works before the first scan finishes.
            paths = [r[0] for r in con.execute("SELECT path FROM notes")]
            self.resolver = Resolver(paths)
        finally:
            con.close()

    # -- one note ----------------------------------------------------------

    def _sync_note(self, con: sqlite3.Connection, rel: str, prev, resolver: Resolver,
                   force: bool, verify: bool = False) -> bool:
        full = self.vault / rel
        st = full.stat()
        if (prev is not None and not force and not verify
                and prev["mtime"] == st.st_mtime and prev["size"] == st.st_size):
            return False                                   # untouched: not even read

        raw = full.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if prev is not None and not force and prev["content_hash"] == digest:
            con.execute("UPDATE notes SET mtime=?, size=? WHERE path=?", (st.st_mtime, st.st_size, rel))
            return False                                   # touched, unchanged: no FTS churn

        text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
        meta, body = parse(text)
        title = note_title(meta, rel)
        con.execute(
            """INSERT INTO notes(path,title,type,tags,created,mtime,size,content_hash)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(path) DO UPDATE SET
                 title=excluded.title, type=excluded.type, tags=excluded.tags,
                 created=excluded.created, mtime=excluded.mtime, size=excluded.size,
                 content_hash=excluded.content_hash""",
            (rel, title, _scalar(meta.get("type")), json.dumps(note_tags(meta), ensure_ascii=False),
             _scalar(meta.get("created")), st.st_mtime, st.st_size, digest),
        )
        # Rebuilding chunks is cheap; the DELETE fires the FTS delete trigger.
        con.execute("DELETE FROM chunks WHERE note_path=?", (rel,))
        pieces = list(chunk(body)) or [(None, "")]         # empty notes stay findable by title
        con.executemany(
            "INSERT INTO chunks(note_path,title,heading,ord,text,embed) VALUES(?,?,?,?,?,?)",
            [(rel, title, h, i, t, int(worth_embedding(t))) for i, (h, t) in enumerate(pieces)],
        )
        con.execute("DELETE FROM todos WHERE note_path=?", (rel,))
        first_line = text[:len(text) - len(body)].count("\n") + 1
        con.executemany(
            "INSERT INTO todos(key,note_path,line,text,done,due) VALUES(?,?,?,?,?,?)",
            [(key, rel, line, task, done, due)
             for key, line, task, done, due in todos.extract(rel, body, first_line)],
        )
        con.execute("DELETE FROM links WHERE src=?", (rel,))
        con.executemany(
            "INSERT OR IGNORE INTO links(src,target,dst) VALUES(?,?,?)",
            [(rel, t, resolver.resolve(t) or t) for t in extract_links(body)],
        )
        return True

    @staticmethod
    def _reresolve(con: sqlite3.Connection, resolver: Resolver) -> None:
        updates = []
        for row in con.execute("SELECT src, target, dst FROM links"):
            dst = resolver.resolve(row["target"]) or row["target"]
            if dst != row["dst"]:
                updates.append((dst, row["src"], row["target"]))
        con.executemany("UPDATE links SET dst=? WHERE src=? AND target=?", updates)

    # -- whole vault -------------------------------------------------------

    def scan(self, force: bool = False, verify: bool = False) -> ScanStats:
        """Incremental rescan. Thread-safe.

        `verify` hashes every file instead of trusting mtime and size (the catch-up
        after downtime). `force` re-chunks everything, which also drops all vectors.
        """
        with self.lock:
            t0 = time.perf_counter()
            stats = ScanStats(full=force)
            files = list(iter_vault(self.vault, self.exclude))
            notes = [f for f in files if f.lower().endswith(".md")]
            attachments = [f for f in files if not f.lower().endswith(".md")]
            resolver = Resolver(notes, attachments)

            con = db.connect(self.db_path)
            try:
                prev = {r["path"]: r for r in con.execute(
                    "SELECT path, mtime, size, content_hash FROM notes")}
                con.execute("BEGIN IMMEDIATE")
                try:
                    seen = set()
                    for rel in notes:
                        try:
                            if self._sync_note(con, rel, prev.get(rel), resolver, force, verify):
                                stats.changed += 1
                            seen.add(rel)
                        except (OSError, UnicodeError) as e:   # vanished mid-scan, unreadable…
                            stats.errors += 1
                            log.warning("Skipping %s: %s", rel, e)
                            if rel in prev:
                                seen.add(rel)                  # keep the old row rather than drop it

                    gone = [p for p in prev if p not in seen]
                    # ON DELETE CASCADE + the delete trigger clear chunks, postings and links.
                    con.executemany("DELETE FROM notes WHERE path=?", [(p,) for p in gone])
                    stats.deleted = len(gone)

                    # New or deleted notes can fix or break links in *unchanged* notes.
                    if force or gone or seen - prev.keys():
                        self._reresolve(con, resolver)

                    stats.notes = len(seen)
                    stats.at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    db.set_meta(con, "last_index", stats.at)
                    con.execute("COMMIT")
                except BaseException:
                    con.execute("ROLLBACK")
                    raise
                if force:
                    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
            finally:
                con.close()

            self.resolver = resolver
            stats.duration_ms = round((time.perf_counter() - t0) * 1000)
            self.last = stats
            if stats.changed or stats.deleted or stats.errors:
                log.info("Indexed %d notes (%d changed, %d deleted, %d errors) in %d ms",
                         stats.notes, stats.changed, stats.deleted, stats.errors, stats.duration_ms)
            return stats

    def beat(self) -> None:
        """Proof that the indexer task is alive, written even when nothing changes."""
        con = db.connect(self.db_path)
        try:
            db.set_meta(con, "heartbeat_indexer", str(time.time()))
        finally:
            con.close()

    # -- vectors -----------------------------------------------------------

    def embed_pending(self, max_batches: int | None = None, skip: frozenset[str] = frozenset(),
                      progress=None) -> int:
        """Embed chunks lacking a vector. Returns how many were stored.

        Commits per batch, so interrupting loses at most one batch and the next
        run resumes. Inference happens outside the lock and any transaction.
        `skip` holds notes that are still being edited.
        """
        if self.embedder is None:
            return 0
        con = db.connect(self.db_path)
        try:
            todo = [r for r in con.execute(PENDING_SQL) if r["note_path"] not in skip]
            if max_batches is not None:
                todo = todo[:max_batches * EMBED_BATCH]
            done = 0
            for i in range(0, len(todo), EMBED_BATCH):
                batch = todo[i:i + EMBED_BATCH]
                vectors = self.embedder.embed_docs(
                    [embed_text(r["title"], r["heading"], r["text"]) for r in batch])
                with self.lock:
                    done += self._store(con, batch, vectors)
                if progress:
                    progress(min(i + EMBED_BATCH, len(todo)), len(todo))
            return done
        finally:
            con.close()

    def _store(self, con: sqlite3.Connection, batch, vectors) -> int:
        stored = 0
        con.execute("BEGIN IMMEDIATE")
        try:
            for row, vector in zip(batch, vectors, strict=True):
                # A rescan may have replaced the chunk meanwhile, and SQLite reuses ids.
                now = con.execute("SELECT title, heading, text FROM chunks WHERE id=?",
                                  (row["id"],)).fetchone()
                if now is None or tuple(now) != (row["title"], row["heading"], row["text"]):
                    continue
                con.execute("DELETE FROM chunks_vec WHERE rowid=?", (row["id"],))
                con.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES(?,?)",
                            (row["id"], serialize_float32(vector)))
                con.execute("INSERT OR REPLACE INTO chunk_vec_state(chunk_id,model,embedded) VALUES(?,?,?)",
                            (row["id"], self.embedder.name, time.time()))
                stored += 1
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        return stored


PENDING_SQL = """
SELECT c.id, c.note_path, c.title, c.heading, c.text
FROM chunks c LEFT JOIN chunk_vec_state s ON s.chunk_id = c.id
WHERE c.embed = 1 AND s.chunk_id IS NULL
ORDER BY c.id
"""
