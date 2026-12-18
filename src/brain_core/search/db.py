"""Schema and connection handling for brain.db.

Everything here is derived state. When SCHEMA_VERSION changes the database is
simply dropped and rebuilt from the vault — no migrations, by design.
"""

import sqlite3
from pathlib import Path

import sqlite_vec

# Bump on any schema *or chunking* change: the index is rebuilt from the vault.
SCHEMA_VERSION = 3
DEFAULT_DIM = 384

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
  text       TEXT NOT NULL,
  embed      INTEGER NOT NULL DEFAULT 0   -- 1 when the chunk is worth a vector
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

-- Markdown checkboxes, done ones included.
CREATE TABLE IF NOT EXISTS todos (
  id        INTEGER PRIMARY KEY,
  key       TEXT NOT NULL,          -- stable across reindexing, used by /done
  note_path TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
  line      INTEGER NOT NULL,       -- 1-based line in the file
  text      TEXT NOT NULL,
  done      INTEGER NOT NULL,
  due       TEXT
);
CREATE INDEX IF NOT EXISTS todos_open ON todos(done, due);
CREATE INDEX IF NOT EXISTS todos_by_note ON todos(note_path);

CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT
);

-- Which chunks currently hold a valid vector, under which model. Kept apart from
-- `chunks` so re-embedding never rewrites chunk text.
CREATE TABLE IF NOT EXISTS chunk_vec_state (
  chunk_id  INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model     TEXT NOT NULL,
  embedded  REAL NOT NULL          -- unix ts
);
"""

# vec0 is a virtual table: no foreign keys, nothing cascades into it. The trigger
# covers every way a chunk can disappear, including ON DELETE CASCADE from notes.
VEC_TABLE = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
  embedding float[{dim}] distance_metric=cosine
)
"""
VEC_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS chunks_vec_ad AFTER DELETE ON chunks BEGIN
  DELETE FROM chunks_vec WHERE rowid = old.id;
END
"""

DROP = """
DROP TRIGGER IF EXISTS chunks_vec_ad;
DROP TABLE IF EXISTS chunk_vec_state;
DROP TABLE IF EXISTS chunks_vec;
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS links;
DROP TABLE IF EXISTS todos;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS notes;
DROP TABLE IF EXISTS meta;
"""


def connect(db_path: Path | str, readonly: bool = False) -> sqlite3.Connection:
    """One connection per thread. Cheap enough to open per request.

    `readonly` is what the API gets: SQLite itself refuses its writes, so only
    the indexer can modify the index.
    """
    if readonly:
        target = Path(db_path).resolve().as_uri() + "?mode=ro"
    else:
        target = str(db_path)
    # FastAPI may open, use and close a request's connection on different pool threads.
    con = sqlite3.connect(target, uri=readonly, timeout=15, isolation_level=None,
                          check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.enable_load_extension(True)
    sqlite_vec.load(con)                          # per connection
    con.enable_load_extension(False)
    if not readonly:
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
    con.execute(VEC_TABLE.format(dim=int(get_meta(con, "embed_dim") or DEFAULT_DIM)))
    con.execute(VEC_TRIGGER)


def use_model(con: sqlite3.Connection, model: str, dim: int) -> bool:
    """Make the vector table belong to `model`. True if it had to be reset.

    A different model makes every stored vector meaningless without anything
    failing, so a mismatch throws them all away.
    """
    if get_meta(con, "embed_model") == model and get_meta(con, "embed_dim") == str(dim):
        return False
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("DROP TRIGGER IF EXISTS chunks_vec_ad")
        con.execute("DROP TABLE IF EXISTS chunks_vec")
        con.execute(VEC_TABLE.format(dim=int(dim)))
        con.execute(VEC_TRIGGER)
        con.execute("DELETE FROM chunk_vec_state")
        set_meta(con, "embed_model", model)
        set_meta(con, "embed_dim", str(dim))
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return True


def get_meta(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
