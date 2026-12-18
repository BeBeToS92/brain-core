"""Markdown checkboxes: extracted at index time, queried for /todo and the digest."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import Counter
from datetime import date

TODO = re.compile(r"^\s*[-*]\s+\[( |x|X)\]\s+(.*)$")
DUE = re.compile(r"(?:📅|due:)\s*(\d{4}-\d{2}-\d{2})")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def extract(path: str, body: str, first_line: int = 1) -> list[tuple[str, int, str, int, str | None]]:
    """[(key, line, text, done, due)], skipping fenced code blocks.

    `first_line` is the file line number of the body's first line. `key` depends on the note,
    the task text and its occurrence, not on row ids or line numbers: it survives reindexing,
    so a `/done_<key>` in an old message can never tick a different task.
    """
    out, fence, seen = [], "", Counter()
    for number, line in enumerate(body.splitlines(), first_line):
        mark = FENCE.match(line)
        if mark:
            run = mark.group(1)
            if not fence:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence):
                fence = ""
            continue
        m = None if fence else TODO.match(line)
        if not m or not m.group(2).strip():
            continue
        text = m.group(2).strip()
        seen[text] += 1
        key = hashlib.sha1(f"{path}\0{text}\0{seen[text]}".encode()).hexdigest()[:8]
        due = DUE.search(text)
        out.append((key, number, text, int(m.group(1) != " "), _valid_date(due.group(1)) if due else None))
    return out


def _valid_date(value: str) -> str | None:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def counts(con: sqlite3.Connection, today: date) -> dict:
    row = con.execute(
        "SELECT count(*), count(CASE WHEN due < ? THEN 1 END) FROM todos WHERE done = 0",
        (today.isoformat(),)).fetchone()
    return {"open": row[0], "overdue": row[1]}


def open_by_note(con: sqlite3.Connection, today: date) -> list[dict]:
    """Open tasks grouped by note. Notes with the earliest due date come first."""
    rows = con.execute(
        """SELECT t.key, t.note_path, n.title, t.line, t.text, t.due
           FROM todos t JOIN notes n ON n.path = t.note_path
           WHERE t.done = 0
           ORDER BY t.due IS NULL, t.due, t.note_path, t.line""").fetchall()
    groups: dict[str, dict] = {}
    for r in rows:                         # first appearance fixes the group order
        group = groups.setdefault(r["note_path"],
                                  {"path": r["note_path"], "title": r["title"], "items": []})
        group["items"].append({"key": r["key"], "line": r["line"], "text": r["text"], "due": r["due"],
                               "overdue": bool(r["due"]) and r["due"] < today.isoformat()})
    return list(groups.values())


def find(con: sqlite3.Connection, key: str) -> sqlite3.Row | None:
    return con.execute(
        """SELECT t.note_path, t.line, t.text, t.done, n.content_hash
           FROM todos t JOIN notes n ON n.path = t.note_path WHERE t.key = ?""", (key,)).fetchone()
