"""Schema and connection handling for brain.db.

Everything here is derived state. When SCHEMA_VERSION changes the database is
simply dropped and rebuilt from the vault — no migrations, by design.
"""

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
  path          TEXT PRIMARY KEY,   -- vault-relative, forward slashes
  title         TEXT NOT NULL,
  type          TEXT,               -- frontmatter `type`
  tags          TEXT,               -- JSON array
  created       TEXT,
  mtime         REAL NOT NULL,
  size          INTEGER NOT NULL DEFAULT 0,
  content_hash  TEXT NOT NULL       -- sha256 of the raw file bytes
);
CREATE INDEX IF NOT EXISTS notes_by_mtime ON notes(mtime);

CREATE TABLE IF NOT EXISTS chunks (
  id         INTEGER PRIMARY KEY,
  note_path  TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
  title      TEXT NOT NULL,         -- denormalised so FTS can rank title hits
  heading    TEXT,                  -- nearest enclosing heading
  ord        INTEGER NOT NULL,
  text       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_note ON chunks(note_path);

-- External-content FTS5: the index stores no copy of the text, only postings.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  title, heading, text,
  content='chunks',
  content_rowid='id',
  tokenize="unicode61 remove_diacritics 2"
);

-- External content means FTS5 does NOT auto-update. These triggers are mandatory.
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title, heading, text)
  VALUES (new.id, new.title, new.heading, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, heading, text)
  VALUES ('delete', old.id, old.title, old.heading, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, heading, text)
  VALUES ('delete', old.id, old.title, old.heading, old.text);
  INSERT INTO chunks_fts(rowid, title, heading, text)
  VALUES (new.id, new.title, new.heading, new.text);
END;

-- Wikilink graph. `target` is the raw link text, `dst` the resolved note path
-- (or the raw target when unresolved). Keeping `target` lets the indexer
-- re-resolve every link when notes appear or disappear, without reparsing.
CREATE TABLE IF NOT EXISTS links (
  src     TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
  target  TEXT NOT NULL,
  dst     TEXT NOT NULL,
  PRIMARY KEY (src, target)
);
CREATE INDEX IF NOT EXISTS links_by_dst ON links(dst);

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT
);
"""

DROP = """
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS links;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS notes;
DROP TABLE IF EXISTS meta;
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    """One connection per thread. Cheap enough to open per request."""
    con = sqlite3.connect(str(db_path), timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")      # concurrent reads while the indexer writes
    con.execute("PRAGMA synchronous = NORMAL")    # derived data; durability isn't worth fsyncs
    con.execute("PRAGMA foreign_keys = ON")       # SQLite defaults this OFF, per connection
    return con


def init(con: sqlite3.Connection) -> None:
    version = con.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        con.executescript(DROP)
        con.executescript(SCHEMA)
        con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    else:
        con.executescript(SCHEMA)


def get_meta(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
