import sqlite3

from brain_core.search import db
from brain_core.search.indexer import (MAX_CHARS, Indexer, Resolver, chunk, extract_links, is_excluded,
                               note_tags, note_title, parse)

from conftest import touch_later


# -- parsing ----------------------------------------------------------------

def test_parse_frontmatter():
    meta, body = parse("---\ntitle: Hello\ntags: [a, b]\n---\nBody\n")
    assert meta == {"title": "Hello", "tags": ["a", "b"]}
    assert body == "Body\n"


def test_parse_malformed_yaml_is_still_searchable():
    meta, body = parse("---\ntitle: [unclosed\n---\nBody text\n")
    assert meta == {}
    assert body == "Body text\n"


def test_parse_no_frontmatter_and_bom():
    assert parse("﻿# Title\n") == ({}, "# Title\n")
    assert parse("Just text") == ({}, "Just text")


def test_parse_non_mapping_frontmatter():
    assert parse("---\n- a\n- b\n---\nx")[0] == {}


def test_title_and_tags():
    assert note_title({"title": "T"}, "a/b.md") == "T"
    assert note_title({"aliases": ["Alias", "Other"]}, "a/b.md") == "Alias"
    assert note_title({}, "a/Stem Name.md") == "Stem Name"
    assert note_tags({"tags": "#a, b"}) == ["a", "b"]
    assert note_tags({"tags": ["#x", None, "y"]}) == ["x", "y"]
    assert note_tags({}) == []


# -- chunking ---------------------------------------------------------------

def test_chunk_splits_on_headings():
    body = "intro\n# One\nfirst\n## Two\nsecond\n"
    assert list(chunk(body)) == [(None, "intro"), ("One", "first"), ("Two", "second")]


def test_chunk_ignores_hash_lines_in_code_and_tags():
    body = "# Real\n```python\n# not a heading\nx = 1\n```\n#tag-not-heading\n"
    pieces = list(chunk(body))
    assert len(pieces) == 1
    assert pieces[0][0] == "Real"
    assert "# not a heading" in pieces[0][1]
    assert "#tag-not-heading" in pieces[0][1]


def test_chunk_windows_long_sections_with_overlap():
    words = " ".join(f"word{i}" for i in range(1000))
    pieces = [t for _, t in chunk("# Long\n" + words)]
    assert len(pieces) > 2
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert pieces[0].split()[-1] in pieces[1].split()      # consecutive windows overlap
    assert pieces[-1].endswith("word999")                  # nothing lost at the end
    assert all(p.split()[0].startswith("word") for p in pieces)   # cut on whitespace


def test_chunk_skips_empty_sections():
    assert list(chunk("# A\n\n# B\ntext\n")) == [("B", "text")]


# -- links ------------------------------------------------------------------

def test_extract_links():
    body = (
        "See [[Note A]], [[folder/Note B#Heading|alias]] and [[Note A]] again.\n"
        "![[diagram.png]] is an attachment, ![[Embedded Note]] is a note.\n"
        "`[[inline code]]`\n```\n[[fenced]]\n```\n"
        "| [[Table Link\\|alias]] |\n"
    )
    assert extract_links(body) == ["Note A", "folder/Note B", "Embedded Note", "Table Link"]


def test_resolver_rules():
    r = Resolver(["a/Unique.md", "x/Dup.md", "y/Dup.md", "deep/path/Thing.md"])
    assert r.resolve("a/Unique") == "a/Unique.md"            # full path
    assert r.resolve("unique") == "a/Unique.md"              # unique basename, case-insensitive
    assert r.resolve("Unique.md") == "a/Unique.md"
    assert r.resolve("Dup") is None                          # ambiguous
    assert r.resolve("y/Dup") == "y/Dup.md"
    assert r.resolve("path/Thing") == "deep/path/Thing.md"   # path suffix
    assert r.resolve("Nope") is None


def test_resolver_media():
    r = Resolver([], ["att/pic.png", "a/b/local.png"])
    assert r.resolve_media("pic.png") == "att/pic.png"
    assert r.resolve_media("local.png", from_note="a/b/note.md") == "a/b/local.png"
    assert r.resolve_media("missing.png") is None


def test_is_excluded():
    ex = ("Templates", "PersonalBrain")
    assert is_excluded(".obsidian/x.md", ex)
    assert is_excluded("a/.git/x.md", ex)
    assert is_excluded("Templates/MOC.md", ex)
    assert is_excluded("PersonalBrain/anything.md", ex)
    assert is_excluded("n.sync-conflict-20261001-1-AB.md", ex)
    assert not is_excluded("TemplatesLike/MOC.md", ex)
    assert not is_excluded("03-Resources/Templates notes.md", ex)


# -- scanning ---------------------------------------------------------------

def _paths(db_path):
    con = db.connect(db_path)
    try:
        return sorted(r[0] for r in con.execute("SELECT path FROM notes"))
    finally:
        con.close()


def test_scan_indexes_only_real_notes(indexer, db_path):
    assert _paths(db_path) == [
        "00-Inbox/2026-10-27 0900 Comprare latte.md",
        "Italiano/Perché.md",
        "Ranking.md",
        "Search Engines.md",
    ]
    assert indexer.last.notes == 4


def test_scan_builds_link_graph(indexer, db_path):
    con = db.connect(db_path)
    links = {(r["src"], r["dst"]) for r in con.execute("SELECT src, dst FROM links")}
    assert ("Search Engines.md", "Ranking.md") in links
    assert ("Ranking.md", "Search Engines.md") in links
    assert ("Search Engines.md", "Missing Note") in links          # raw target when unresolved


def test_incremental_rescan_is_a_noop(indexer):
    stats = indexer.scan()
    assert stats.changed == 0 and stats.deleted == 0


def test_touched_but_unchanged_file_is_not_reindexed(indexer, vault):
    touch_later(vault / "Ranking.md")
    assert indexer.scan().changed == 0


def test_frontmatter_only_change_is_reindexed(indexer, vault, db_path):
    p = vault / "Italiano/Perché.md"
    p.write_text(p.read_text(encoding="utf-8").replace("Perché funziona", "Nuovo titolo"), encoding="utf-8")
    touch_later(p)
    assert indexer.scan().changed == 1
    con = db.connect(db_path)
    row = con.execute("SELECT title FROM notes WHERE path=?", ("Italiano/Perché.md",)).fetchone()
    assert row[0] == "Nuovo titolo"


def test_deleted_note_disappears_everywhere(indexer, vault, db_path):
    (vault / "Ranking.md").unlink()
    assert indexer.scan().deleted == 1
    con = db.connect(db_path)
    assert con.execute("SELECT COUNT(*) FROM chunks WHERE note_path='Ranking.md'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH 'reciprocal'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM links WHERE src='Ranking.md'").fetchone()[0] == 0
    # the link *to* it is now broken and stored as its raw target
    dst = con.execute("SELECT dst FROM links WHERE src='Search Engines.md' AND target='Ranking'").fetchone()[0]
    assert dst == "Ranking"


def test_new_note_fixes_links_in_unchanged_notes(indexer, vault, db_path):
    (vault / "Missing Note.md").write_text("now exists\n", encoding="utf-8")
    indexer.scan()
    con = db.connect(db_path)
    dst = con.execute(
        "SELECT dst FROM links WHERE src='Search Engines.md' AND target='Missing Note'").fetchone()[0]
    assert dst == "Missing Note.md"


def test_rebuild_from_empty_db_is_identical(indexer, vault, db_path, tmp_path):
    def dump(path):
        con = sqlite3.connect(path)
        try:
            return (
                con.execute("SELECT path,title,type,tags,created,content_hash FROM notes ORDER BY path").fetchall(),
                con.execute("SELECT note_path,heading,ord,text FROM chunks ORDER BY note_path,ord").fetchall(),
                con.execute("SELECT src,target,dst FROM links ORDER BY src,target").fetchall(),
            )
        finally:
            con.close()

    other = tmp_path / "rebuilt.db"
    Indexer(vault=vault, db_path=other, exclude=("Templates",)).scan()
    assert dump(db_path) == dump(other)


def test_force_rescan_reprocesses_everything(indexer):
    assert indexer.scan(force=True).changed == 4


def test_schema_version_change_rebuilds(db_path, indexer):
    con = db.connect(db_path)
    con.execute("PRAGMA user_version = 999")
    con.close()
    Indexer(vault=indexer.vault, db_path=db_path)            # re-init drops and recreates
    assert _paths(db_path) == []
