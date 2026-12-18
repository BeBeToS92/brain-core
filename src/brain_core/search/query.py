"""Keyword, vector and hybrid ranking, related notes and link hygiene. Read-only.

`keyword_search()` and `vector_search()` both return a ranked list of
(chunk_id, note_path, score); `hybrid()` fuses them with Reciprocal Rank Fusion.
`search()` is the keyword-only grouped view.
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import sqlite3
from array import array

from sqlite_vec import serialize_float32

from .embed import Embedder, embed_text

log = logging.getLogger(__name__)

RRF_K = 60
DEPTH = 50                 # RRF needs depth: fetch 50 from each ranker, return fewer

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


# Question words that would match nearly every chunk (English and Italian).
STOPWORDS = frozenset("""
and are about can did does for from had has have how its that the their there this was what when
where which who why with you your
alla alle che chi come con cosa cui dal dalla degli del della delle dello dove gli nel nella per
perché più quale quali quando quanto questa questo sono sul sulla una uno
""".split())


def any_term_query(raw: str) -> str:
    """For questions: OR the meaningful words. Requiring all of them matches almost nothing."""
    terms = [t for t in _terms(raw) if len(t) > 2 and t.lower() not in STOPWORDS]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


def keyword_search(con: sqlite3.Connection, raw: str, limit: int = 50,
                   any_term: bool = False) -> list[tuple[int, str, float]]:
    """Ranked chunk hits: [(chunk_id, note_path, score)], best first."""
    q = any_term_query(raw) if any_term else fts_query(raw)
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
# Vectors and fusion
# ---------------------------------------------------------------------------

VEC_SQL = """
SELECT c.id, c.note_path, v.distance
FROM (SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?) v
JOIN chunks c ON c.id = v.rowid
ORDER BY v.distance
"""


def _nearest(con: sqlite3.Connection, vector, limit: int) -> list[tuple[int, str, float]]:
    return [(r[0], r[1], r[2]) for r in con.execute(VEC_SQL, (serialize_float32(vector), limit))]


def _same_model(con: sqlite3.Connection, embedder: Embedder) -> bool:
    row = con.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
    return bool(row) and row[0] == embedder.name


def vector_search(con: sqlite3.Connection, raw: str, embedder: Embedder | None,
                  limit: int = DEPTH) -> list[tuple[int, str, float]]:
    """[(chunk_id, note_path, cosine distance)], nearest first.

    Empty when there is no usable model, so search degrades to keywords instead of failing.
    """
    if embedder is None or not _terms(raw) or not _same_model(con, embedder):
        return []
    try:
        vector = embedder.embed_query(raw)
    except Exception:
        log.exception("Query embedding failed; keyword results only")
        return []
    return _nearest(con, vector, limit)


def rrf(*rankings: list, k: int = RRF_K) -> dict:
    """score(d) = sum over rankers of 1 / (k + rank). Ranks only, so no score normalisation."""
    fused: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def _plain_snippet(text: str, width: int = 200) -> str:
    flat = " ".join(text.split())
    return html.escape(flat[:width] + ("…" if len(flat) > width else ""))


def hybrid(con: sqlite3.Connection, raw: str, embedder: Embedder | None, limit: int = 30,
           mode: str = "hybrid") -> list[dict]:
    """One result per note, best fused chunk first. `mode`: hybrid, kw or vec.

    Each hit says how the note was found: `match` is keyword, semantic or both.
    """
    limit = max(1, min(limit, 200))
    depth = max(DEPTH, limit * 3)
    kw = keyword_search(con, raw, depth) if mode != "vec" else []
    vec = vector_search(con, raw, embedder, depth) if mode != "kw" else []
    fused = rrf([h[0] for h in kw], [h[0] for h in vec])
    if not fused:
        return []

    marks = ",".join("?" * len(fused))
    rows = {r["id"]: r for r in con.execute(
        f"""SELECT c.id, c.note_path, n.title, c.heading, c.text, n.type, n.tags, n.mtime
            FROM chunks c JOIN notes n ON n.path = c.note_path WHERE c.id IN ({marks})""",
        list(fused))}
    snippets: dict[int, str] = {}
    if kw:
        for r in con.execute(SEARCH_SQL, (fts_query(raw), depth)):
            snippets[r["id"]] = snippet_html(r["snip"] or "")

    kw_notes, vec_notes = {h[1] for h in kw}, {h[1] for h in vec}
    best: dict[str, dict] = {}
    for cid in sorted(fused, key=lambda c: (-fused[c], c)):
        row = rows.get(cid)
        if row is None:
            continue
        path = row["note_path"]
        hit = best.get(path)
        if hit is None:
            in_kw, in_vec = path in kw_notes, path in vec_notes
            best[path] = {
                "path": path, "title": row["title"], "heading": row["heading"],
                "snippet": snippets.get(cid) or _plain_snippet(row["text"]),
                "score": fused[cid], "chunk_id": cid, "hits": 1, "type": row["type"],
                "tags": json.loads(row["tags"] or "[]"), "mtime": row["mtime"],
                "sources": {"kw": in_kw, "vec": in_vec},
                "match": "both" if in_kw and in_vec else "keyword" if in_kw else "semantic",
            }
        else:
            hit["hits"] += 1
    return list(best.values())[:limit]


def _unit(vector) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _note_vectors(con: sqlite3.Connection, path: str, embedder: Embedder | None) -> list:
    vectors = [array("f", r[0]) for r in con.execute(
        """SELECT v.embedding FROM chunks_vec v JOIN chunks c ON c.id = v.rowid
           WHERE c.note_path = ?""", (path,))]
    if vectors or embedder is None or not _same_model(con, embedder):
        return vectors
    # A short capture has no stored vector (or none yet): embed it on the spot.
    rows = con.execute("SELECT title, heading, text FROM chunks WHERE note_path=? ORDER BY ord LIMIT 8",
                       (path,)).fetchall()
    if not rows:
        return []
    try:
        return embedder.embed_docs([embed_text(r[0], r[1], r[2]) for r in rows])
    except Exception:
        log.exception("Embedding %s failed", path)
        return []


def related(con: sqlite3.Connection, path: str, embedder: Embedder | None = None,
            limit: int = 5) -> list[dict]:
    """Notes nearest to this one's centroid that are not already linked to or from it."""
    vectors = _note_vectors(con, path, embedder)
    if not vectors:
        return []
    centroid = [sum(col) / len(vectors) for col in zip(*(_unit(v) for v in vectors))]
    seen = {path} | {r[0] for r in con.execute(
        "SELECT dst FROM links WHERE src=? UNION SELECT src FROM links WHERE dst=?", (path, path))}
    out = []
    for _cid, candidate, distance in _nearest(con, centroid, 200):
        if candidate in seen:
            continue
        seen.add(candidate)
        title = con.execute("SELECT title FROM notes WHERE path=?", (candidate,)).fetchone()[0]
        out.append({"path": candidate, "title": title, "similarity": round(1 - distance, 3)})
        if len(out) == limit:
            break
    return out


def orphans(con: sqlite3.Connection, daily_dir: str = "Daily") -> list[dict]:
    """Notes nothing else links to. Hubs (MOCs) and daily notes are meant to be that way."""
    prefix = daily_dir.strip("/") + "/"
    rows = con.execute(
        """SELECT n.path, n.title FROM notes n
           WHERE NOT EXISTS (SELECT 1 FROM links l WHERE l.dst = n.path AND l.src != n.path)
             AND lower(COALESCE(n.type, '')) NOT IN ('moc', 'daily', 'log')
             AND substr(n.path, 1, ?) != ?
           ORDER BY n.created DESC, n.path""", (len(prefix), prefix))
    return [{"path": r["path"], "title": r["title"]} for r in rows]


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


def vector_stats(con: sqlite3.Connection) -> dict:
    embedded = con.execute("SELECT COUNT(*) FROM chunk_vec_state").fetchone()[0]
    pending = con.execute(
        """SELECT COUNT(*) FROM chunks c WHERE c.embed = 1
           AND NOT EXISTS (SELECT 1 FROM chunk_vec_state s WHERE s.chunk_id = c.id)""").fetchone()[0]
    model = con.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
    return {"embedded": embedded, "pending": pending, "embed_model": model[0] if model else None}


def stats(con: sqlite3.Connection) -> dict:
    notes = con.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    links = con.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    return {"notes": notes, "chunks": chunks, "links": links}
