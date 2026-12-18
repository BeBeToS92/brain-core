"""One old note a day. A shuffle with good taste and a mute button, not spaced repetition."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from datetime import date

from .search import query
from .search.embed import Embedder
from .state import State

DAY = 86400.0
MIN_AGE_DAYS = 90
REPEAT_DAYS = 182
SNOOZE_DAYS = 30
MIN_CHUNKS = 2                 # without this you get served stubs and link-only notes
SKIP_TYPES = ("moc", "daily", "log", "inbox")
SNIPPET_CHARS = 120


def note_id(path: str) -> str:
    """Short id for button payloads (Telegram allows 64 bytes, paths are longer)."""
    return hashlib.sha1(path.encode()).hexdigest()[:10]


def candidates(con: sqlite3.Connection, now: float, excluded_dirs: tuple[str, ...]) -> list[str]:
    rows = con.execute(
        f"""SELECT n.path FROM notes n
            WHERE n.mtime < ?
              AND lower(COALESCE(n.type, '')) NOT IN ({",".join("?" * len(SKIP_TYPES))})
              AND (SELECT count(*) FROM chunks c WHERE c.note_path = n.path) >= ?""",
        (now - MIN_AGE_DAYS * DAY, *SKIP_TYPES, MIN_CHUNKS))
    prefixes = tuple(d.strip("/") + "/" for d in excluded_dirs)
    return [r[0] for r in rows if not r[0].startswith(prefixes)]


def eligible(row: dict | None, now: float) -> bool:
    if row is None:
        return True
    if row["action"] == "archived":
        return False
    if row["action"] == "snoozed":
        # A snooze is a date to come back on, so it overrides the six month rule.
        return (row["snooze_til"] or 0) < now
    return row["shown"] is None or row["shown"] < now - REPEAT_DAYS * DAY


def pick(con: sqlite3.Connection, state: State, today: date, now: float,
         excluded_dirs: tuple[str, ...], rng: random.Random | None = None) -> str | None:
    """Today's note. Stable for the whole day, so /digest does not burn through the vault."""
    stored_day, _, stored = (state.get("resurface_today") or "").partition("|")
    rows = state.resurface_rows()
    if stored_day == today.isoformat() and stored:
        if (rows.get(stored) or {}).get("action") in ("archived", "snoozed"):
            return None                              # dismissed: no replacement today
        if con.execute("SELECT 1 FROM notes WHERE path=?", (stored,)).fetchone():
            return stored
    pool = [p for p in candidates(con, now, excluded_dirs) if eligible(rows.get(p), now)]
    if not pool:
        return None
    never = [p for p in pool if not (rows.get(p) or {}).get("times")]
    path = (rng or random.Random()).choice(never or pool)
    state.set("resurface_today", f"{today.isoformat()}|{path}")
    return path


def card(con: sqlite3.Connection, path: str, embedder: Embedder | None,
         excluded_dirs: tuple[str, ...]) -> dict:
    title = con.execute("SELECT title FROM notes WHERE path=?", (path,)).fetchone()[0]
    text = ""
    for r in con.execute("SELECT text FROM chunks WHERE note_path=? ORDER BY ord", (path,)):
        lines = [x.strip() for x in r[0].splitlines()]
        prose = " ".join(x for x in lines if x and not x.startswith(("#", "```", "|", ">", "![")))
        if len(prose) > len(text):
            text = prose
        if len(text) >= SNIPPET_CHARS // 2:
            break
    if len(text) > SNIPPET_CHARS:
        text = text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
    neighbour = None
    if embedder:
        prefixes = tuple(d.strip("/") + "/" for d in excluded_dirs)
        neighbour = next((n["title"] for n in query.related(con, path, embedder, 5)
                          if not n["path"].startswith(prefixes)), None)
    return {"id": note_id(path), "path": path, "title": title, "snippet": text,
            "neighbour": neighbour}


def act(state: State, con: sqlite3.Connection, ident: str, action: str, now: float) -> str | None:
    """Record a button tap. Returns the note path, or None for an unknown id."""
    path = next((r[0] for r in con.execute("SELECT path FROM notes") if note_id(r[0]) == ident), None)
    if path is None:
        return None
    state.set_action(path, action, now + SNOOZE_DAYS * DAY if action == "snoozed" else None)
    return path
