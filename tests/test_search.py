import pytest

from brain_core.search import db, query as search
from brain_core.search.indexer import Indexer
from brain_core.search.query import fts_query


@pytest.fixture
def con(indexer, db_path):
    c = db.connect(db_path)
    yield c
    c.close()


def paths(results):
    return [r["path"] for r in results]


# -- query sanitisation -----------------------------------------------------

@pytest.mark.parametrize("raw", [
    '"', '""', '"unbalanced', '*', '-', '--', 'NEAR', 'NEAR(a b)', 'a OR b', 'a AND NOT b',
    'title:foo', '{text}: x', '(', ')', '^start', "l'acqua", '- * " NEAR', 'a + b', '\\', '%_',
    'ranking"', "'", "rank*", "\x00", "\U0001F642", "",
])
def test_hostile_queries_never_raise(con, raw):
    search.search(con, raw)                      # must not raise OperationalError
    search.keyword_search(con, raw)


def test_fts_query_shapes():
    assert fts_query("hello world") == '"hello"* "world"*'
    assert fts_query('"exact phrase" tail') == '"exact phrase" "tail"*'
    assert fts_query('"unbalanced phrase') == '"unbalanced"* "phrase"*'
    assert fts_query("- * NEAR") == '"NEAR"*'
    assert fts_query("   ") == ""


# -- ranking ----------------------------------------------------------------

def test_prefix_match(con):
    assert "Search Engines.md" in paths(search.search(con, "tokeniz"))


def test_accent_insensitive(con):
    assert paths(search.search(con, "perche")) == ["Italiano/Perché.md"]
    assert paths(search.search(con, "caffettièra")) == ["Italiano/Perché.md"]


def test_exact_phrase(con):
    assert paths(search.search(con, '"rank fusion"')) == ["Ranking.md"]
    assert search.search(con, '"fusion rank"') == []


def test_rare_word(con):
    assert paths(search.search(con, "caffettiera")) == ["Italiano/Perché.md"]


def test_title_hits_outrank_body_mentions(con):
    # "Ranking" is the title of one note and only a body word in the other.
    assert paths(search.search(con, "ranking"))[0] == "Ranking.md"


def test_excluded_folders_never_surface(con):
    found = paths(search.search(con, "ranking"))
    assert not any(p.startswith(("Templates/", ".obsidian/", ".stversions/")) for p in found)
    assert not any("sync-conflict" in p for p in found)


def test_grouped_one_result_per_note(vault, db_path):
    sections = "\n".join(f"## Section {i}\nzebra stripes number {i}\n" for i in range(8))
    (vault / "Zebra.md").write_text(sections, encoding="utf-8")
    (vault / "Other.md").write_text("one zebra here\n", encoding="utf-8")
    Indexer(vault=vault, db_path=db_path, exclude=("Templates",)).scan()
    c = db.connect(db_path)
    results = search.search(c, "zebra")
    assert sorted(paths(results)) == ["Other.md", "Zebra.md"]
    assert next(r for r in results if r["path"] == "Zebra.md")["hits"] == 8


def test_snippet_is_html_safe(vault, db_path):
    (vault / "Evil.md").write_text('<script>alert("x")</script> marmalade <b>bold</b>\n', encoding="utf-8")
    Indexer(vault=vault, db_path=db_path, exclude=("Templates",)).scan()
    c = db.connect(db_path)
    snip = search.search(c, "marmalade")[0]["snippet"]
    assert "<script>" not in snip and "<b>" not in snip
    assert "&lt;script&gt;" in snip
    assert "<mark>marmalade</mark>" in snip


def test_title_only_note_is_findable(vault, db_path):
    (vault / "Empty.md").write_text("---\ntitle: Xylophone Ideas\n---\n", encoding="utf-8")
    Indexer(vault=vault, db_path=db_path).scan()
    c = db.connect(db_path)
    assert paths(search.search(c, "xylophone")) == ["Empty.md"]


def test_keyword_search_shape_for_phase3(con):
    hits = search.keyword_search(con, "ranking")
    assert hits and all(isinstance(cid, int) and isinstance(p, str) and isinstance(s, float)
                        for cid, p, s in hits)
    assert [h[2] for h in hits] == sorted(h[2] for h in hits)


# -- listings ---------------------------------------------------------------

def test_inbox(con):
    count, notes = search.inbox(con, "00-Inbox", "inbox")
    assert count == 1
    assert notes[0]["path"] == "00-Inbox/2026-10-27 0900 Comprare latte.md"


def test_backlinks_and_broken(con):
    assert [b["path"] for b in search.backlinks(con, "Ranking.md")] == ["Search Engines.md"]
    assert search.broken_links(con, "Search Engines.md") == [
        {"src": "Search Engines.md", "target": "Missing Note"}]
