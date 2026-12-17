"""FTS5 query building and ranking. Pure layer: stdlib only.

Phase 3 contract: `keyword_search()` returns a ranked list of
(chunk_id, note_path, score). Vector search will return the same shape and the
two get fused with Reciprocal Rank Fusion; `search()` stays the grouped view.
"""

from __future__ import annotations

import html
import json
import re
import sqlite3

TERM = re.compile(r"[\w'-]+", re.UNICODE)
WORD = re.compile(r"\w", re.UNICODE)
PHRASE = re.compile(r'"([^"]*)"')

# Column weights for bm25(): title, heading, text. A hit in the title is worth
# more than the same word buried in a paragraph.
WEIGHTS = (6.0, 2.0, 1.0)

# Snippet markers that cannot appear in note text, swapped for <mark> after
# HTML-escaping — snippet() returns raw note text, which may contain markup.
_OPEN, _CLOSE = "\x02", "\x03"


def _terms(text: str) -> list[str]:
    return [t.strip("'-") for t in TERM.findall(text) if WORD.search(t)]


def fts_query(raw: str) -> str:
    """User text → safe FTS5 MATCH expression.

    Raw input goes nowhere near MATCH: bare `-`, `*`, `"`, `NEAR`, `OR`, `:`,
    and unbalanced quotes are FTS5 syntax and raise OperationalError. Every
    term is re-emitted as a quoted string, which neutralises all of it.

    - "balanced quotes" → an exact phrase
    - bare words        → prefix match (`"word"*`), which is what people expect while typing
    - everything is ANDed
    """
    parts: list[str] = []
    pos = 0
    if raw.count('"') % 2:                  # unbalanced: treat quotes as noise
        raw = raw.replace('"', " ")
    for m in PHRASE.finditer(raw):
        parts += [f'"{t}"*' for t in _terms(raw[pos:m.start()])]
        phrase = _terms(m.group(1))
        if phrase:
            parts.append('"' + " ".join(phrase) + '"')
        pos = m.end()
    parts += [f'"{t}"*' for t in _terms(raw[pos:])]
    return " ".join(parts)


KEYWORD_SQL = f"""
SELECT c.id, c.note_path, bm25(chunks_fts, {", ".join(map(str, WEIGHTS))}) AS score
FROM chunks_fts
JOIN chunks c ON c.id = chunks_fts.rowid
WHERE chunks_fts MATCH ?
ORDER BY score            -- bm25() is negative; lower is better
LIMIT ?
"""

SEARCH_SQL = f"""
SELECT c.id, c.note_path, n.title, c.heading, n.type, n.tags, n.mtime,
       snippet(chunks_fts, 2, '{_OPEN}', '{_CLOSE}', '…', 16) AS snip,
       bm25(chunks_fts, {", ".join(map(str, WEIGHTS))}) AS score
FROM chunks_fts
JOIN chunks c ON c.id = chunks_fts.rowid
JOIN notes  n ON n.path = c.note_path
WHERE chunks_fts MATCH ?
ORDER BY score
LIMIT ?
"""


def keyword_search(con: sqlite3.Connection, raw: str, limit: int = 50) -> list[tuple[int, str, float]]:
    """Ranked chunk hits: [(chunk_id, note_path, score)], best first."""
    q = fts_query(raw)
    if not q:
        return []
    return [(r[0], r[1], r[2]) for r in con.execute(KEYWORD_SQL, (q, limit))]


def snippet_html(snip: str) -> str:
    """Escape note text, then turn the sentinel markers into <mark>."""
    text = html.escape(" ".join(snip.split()))
    return text.replace(_OPEN, "<mark>").replace(_CLOSE, "</mark>")


def search(con: sqlite3.Connection, raw: str, limit: int = 30) -> list[dict]:
    """One result per note, keeping its best-scoring chunk, best first.

    `snippet` is HTML-safe: escaped note text with <mark> around matches.
    """
    q = fts_query(raw)
    if not q:
        return []
    limit = max(1, min(limit, 200))
    # Over-fetch chunks: several may belong to the same note.
    rows = con.execute(SEARCH_SQL, (q, limit * 5)).fetchall()
    best: dict[str, dict] = {}
    for cid, path, title, heading, ntype, tags, mtime, snip, score in rows:
        hit = best.get(path)
        if hit is None:
            best[path] = {
                "path": path, "title": title, "heading": heading,
                "snippet": snippet_html(snip or ""), "score": score,
                "chunk_id": cid, "hits": 1, "type": ntype,
                "tags": json.loads(tags or "[]"), "mtime": mtime,
            }
        else:
            hit["hits"] += 1
    return sorted(best.values(), key=lambda r: r["score"])[:limit]


# ---------------------------------------------------------------------------
# Non-FTS listing queries used by the home page, the note page and the bot
# ---------------------------------------------------------------------------

def recent(con: sqlite3.Connection, limit: int = 10) -> list[dict]:
    rows = con.execute(
        "SELECT path, title, type, mtime FROM notes ORDER BY mtime DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]


def inbox(con: sqlite3.Connection, inbox_dir: str, tag: str, limit: int = 50) -> tuple[int, list[dict]]:
    """Notes tagged `tag` or living under `inbox_dir`: (count, newest first)."""
    where = """
      FROM notes n
      WHERE n.path LIKE ? ESCAPE '\\'
         OR EXISTS (SELECT 1 FROM json_each(n.tags) WHERE json_each.value = ?)
    """
    prefix = inbox_dir.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
    count = con.execute("SELECT COUNT(*) " + where, (prefix, tag)).fetchone()[0]
    rows = con.execute(
        "SELECT n.path, n.title, n.created, n.mtime " + where + " ORDER BY n.mtime DESC LIMIT ?",
        (prefix, tag, limit))
    return count, [dict(r) for r in rows]


def backlinks(con: sqlite3.Connection, path: str) -> list[dict]:
    rows = con.execute(
        """SELECT n.path, n.title FROM links l JOIN notes n ON n.path = l.src
           WHERE l.dst = ? AND l.src != ? ORDER BY n.title COLLATE NOCASE""", (path, path))
    return [dict(r) for r in rows]


def broken_links(con: sqlite3.Connection, path: str | None = None) -> list[dict]:
    """Links whose destination is not a note. Per note, or vault-wide."""
    sql = """SELECT l.src, l.target FROM links l
             WHERE NOT EXISTS (SELECT 1 FROM notes n WHERE n.path = l.dst)"""
    args: tuple = ()
    if path:
        sql += " AND l.src = ?"
        args = (path,)
    return [dict(r) for r in con.execute(sql + " ORDER BY l.src, l.target", args)]


def stats(con: sqlite3.Connection) -> dict:
    notes = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    links = con.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    return {"notes": notes, "chunks": chunks, "links": links}
