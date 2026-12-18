"""state.db: the few things that cannot be rebuilt from the vault.

brain.db is derived state and gets dropped on schema changes. What you snoozed or archived,
and which alerts and digests were already sent, must survive that, so it lives here.
Losing this file is harmless but forgetful: archived notes may resurface again.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS resurface (
  path       TEXT PRIMARY KEY,
  shown      REAL,          -- last shown, unix ts
  times      INTEGER NOT NULL DEFAULT 0,
  action     TEXT,          -- opened | snoozed | archived | ignored
  snooze_til REAL
);
"""


class State:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _con(self):
        con = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()

    def get(self, key: str) -> str | None:
        with self._con() as con:
            row = con.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        with self._con() as con:
            con.execute("INSERT INTO kv(key,value) VALUES(?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def resurface_rows(self) -> dict[str, dict]:
        with self._con() as con:
            return {r["path"]: dict(r) for r in con.execute("SELECT * FROM resurface")}

    def mark_shown(self, path: str, now: float) -> None:
        """Once per day per note, however many times /digest repeats the card."""
        with self._con() as con:
            con.execute(
                """INSERT INTO resurface(path, shown, times, action) VALUES(?,?,1,'ignored')
                   ON CONFLICT(path) DO UPDATE SET shown=excluded.shown, times=times+1,
                     action='ignored', snooze_til=NULL
                   WHERE resurface.action IS NOT 'archived'
                     AND (resurface.shown IS NULL OR resurface.shown < excluded.shown - 43200)""",
                (path, now))

    def set_action(self, path: str, action: str, snooze_til: float | None = None) -> None:
        with self._con() as con:
            con.execute(
                """INSERT INTO resurface(path, action, snooze_til) VALUES(?,?,?)
                   ON CONFLICT(path) DO UPDATE SET action=excluded.action, snooze_til=excluded.snooze_til""",
                (path, action, snooze_til))
