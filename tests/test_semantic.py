"""Phase 4: chunking v2, vectors, fusion, related notes, the watcher. No model is downloaded."""

import hashlib
import re
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brain_core.api.web import create_app
from brain_core.search import db, query as search
from brain_core.search.embed import embed_text, worth_embedding
from brain_core.search.indexer import MAX_CHARS, Indexer, chunk
from brain_core.search.watcher import Watcher

from conftest import touch_later
from test_web import BEARER, cfg  # noqa: F401  (fixture)

# The fake "understands" one paraphrase: these words share a meaning, not letters.
SYNONYMS = {"block": "placement", "spots": "placement", "placement": "placement",
            "meeple": "placement", "occupy": "placement"}
FILLER = "the of a an and to in is it you your where that other others players".split()


class FakeEmbedder:
    def __init__(self, name="fake-v1", dim=64):
        self.name, self.dim = name, dim
        self.docs: list[str] = []

    def _vector(self, text):
        v = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            if word in FILLER:
                continue
            word = SYNONYMS.get(word, word)
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v if any(v) else [1.0] + v[1:]

    def embed_docs(self, texts):
        self.docs += texts
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def note(body: str, **meta) -> str:
    head = "".join(f"{k}: {v}\n" for k, v in meta.items())
    return f"---\n{head}---\n{body}\n" if head else body + "\n"


WORKERS = ("Worker placement games let a meeple occupy an action so that rivals cannot "
           "choose the same action during the current round of the game.")
AGRICOLA = ("Agricola is a farming game built on worker placement: each meeple you occupy "
            "removes one action from everybody else until the round finishes.")
SOUP = ("Simmer the onion soup slowly with butter, thyme and stale bread, then finish it "
        "under the grill with plenty of grated cheese on top.")


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    files = {
        "Mechanics.md": note(WORKERS, title="Mechanics"),
        "Agricola.md": note(AGRICOLA, title="Agricola"),
        "Caylus.md": note("See [[Mechanics]]. " + AGRICOLA.replace("Agricola", "Caylus"), title="Caylus"),
        "Soup.md": note(SOUP, title="Soup"),
        "Hub.md": note("[[Soup]]", type="moc"),
        "Daily/2026-01-01.md": note(SOUP),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))
    return root.resolve()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def indexer(vault, db_path, embedder):
    idx = Indexer(vault=vault, db_path=db_path, embedder=embedder)
    idx.scan()
    idx.embed_pending()
    return idx


@pytest.fixture
def con(indexer, db_path):
    c = db.connect(db_path, readonly=True)
    yield c
    c.close()


def count(db_path, sql, *args):
    c = db.connect(db_path)
    try:
        return c.execute(sql, args).fetchone()[0]
    finally:
        c.close()


def assert_vectors_consistent(db_path):
    embeddable = count(db_path, "SELECT COUNT(*) FROM chunks WHERE embed=1")
    assert count(db_path, "SELECT COUNT(*) FROM chunks_vec") == embeddable
    assert count(db_path, "SELECT COUNT(*) FROM chunk_vec_state") == embeddable
    assert count(db_path, "SELECT COUNT(*) FROM chunks_vec "
                          "WHERE rowid NOT IN (SELECT id FROM chunks WHERE embed=1)") == 0


# -- chunking ---------------------------------------------------------------

def test_long_sections_are_cut_on_sentences():
    body = " ".join(f"Sentence number {i} says something." for i in range(200))
    pieces = [t for _, t in chunk(body)]
    assert len(pieces) > 4
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert all(p.endswith("something.") for p in pieces)


def test_worth_embedding():
    assert worth_embedding(WORKERS)
    assert not worth_embedding("| --- | --- | --- |\n|---|---|---|")
    assert not worth_embedding("- [[A]]\n- [[B]]\n---")
    assert not worth_embedding("Comprare latte")


def test_embedded_text_carries_the_breadcrumb(indexer, embedder):
    assert embed_text("Note", "Part", "body") == "Note › Part\n\nbody"
    assert any(d.startswith("Agricola\n\n") for d in embedder.docs)


# -- index consistency ------------------------------------------------------

def test_edit_delete_and_new_note_leave_no_orphan_vectors(indexer, vault, db_path):
    assert_vectors_consistent(db_path)
    (vault / "Soup.md").write_text(note(SOUP + "\n\n## More\n\n" + WORKERS), encoding="utf-8")
    touch_later(vault / "Soup.md")
    (vault / "Agricola.md").unlink()                  # removed through ON DELETE CASCADE
    indexer.scan()
    indexer.embed_pending()
    assert_vectors_consistent(db_path)


def test_embedding_is_resumable_and_skips_notes_being_edited(vault, db_path, embedder):
    idx = Indexer(vault=vault, db_path=db_path, embedder=embedder)
    idx.scan()
    first = idx.embed_pending(skip=frozenset({"Soup.md"}))
    assert first > 0 and not any(d.startswith("Soup\n") for d in embedder.docs)
    assert idx.embed_pending() == 1
    assert idx.embed_pending() == 0
    assert_vectors_consistent(db_path)


def test_model_change_discards_vectors(indexer, vault, db_path):
    other = FakeEmbedder("fake-v2", dim=32)
    idx = Indexer(vault=vault, db_path=db_path, embedder=other)
    assert count(db_path, "SELECT COUNT(*) FROM chunks_vec") == 0
    assert idx.embed_pending() > 0
    assert_vectors_consistent(db_path)


def test_same_model_keeps_vectors(indexer, vault, db_path, embedder):
    before = len(embedder.docs)
    idx = Indexer(vault=vault, db_path=db_path, embedder=embedder)
    idx.scan(verify=True)
    assert idx.embed_pending() == 0 and len(embedder.docs) == before


def test_stale_vector_is_never_served_under_another_model(con):
    assert search.vector_search(con, "meeple", FakeEmbedder("fake-v2")) == []


def test_chunk_replaced_during_inference_is_not_stored(vault, db_path, embedder):
    idx = Indexer(vault=vault, db_path=db_path, embedder=embedder)
    idx.scan()
    real = embedder.embed_docs

    def edit_then_embed(texts):
        (vault / "Soup.md").write_text("Completely different words now. " * 8, encoding="utf-8")
        touch_later(vault / "Soup.md")
        idx.scan()
        embedder.embed_docs = real
        return real(texts)

    embedder.embed_docs = edit_then_embed
    idx.embed_pending()
    idx.embed_pending()
    assert_vectors_consistent(db_path)


def test_api_connection_cannot_write(con):
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM notes")
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM chunks_vec")


def test_search_package_never_imports_the_note_writer():
    package = Path(db.__file__).parent
    for module in package.glob("*.py"):
        source = module.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import) .*(\.\.api|brain_core\.api)", source, re.M), module.name


# -- ranking ----------------------------------------------------------------

def test_rrf():
    fused = search.rrf([1, 2], [2, 3])
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert sorted(fused, key=fused.get, reverse=True) == [2, 1, 3]


def test_paraphrase_needs_vectors(con, embedder):
    q = "block spots"
    assert search.hybrid(con, q, None) == []
    hits = search.hybrid(con, q, embedder)
    assert hits[0]["path"] in {"Mechanics.md", "Agricola.md", "Caylus.md"}
    assert hits[0]["match"] == "semantic" and hits[0]["snippet"]
    assert [h["path"] for h in hits].index("Soup.md") > 2


def test_exact_token_stays_first_and_is_marked_both(con, embedder):
    top = search.hybrid(con, "thyme", embedder)[0]
    assert top["path"] in {"Soup.md", "Daily/2026-01-01.md"}
    assert top["match"] == "both" and "<mark>thyme</mark>" in top["snippet"]


def test_modes(con, embedder):
    assert {h["match"] for h in search.hybrid(con, "meeple", embedder, mode="kw")} == {"keyword"}
    assert {h["match"] for h in search.hybrid(con, "meeple", embedder, mode="vec")} == {"semantic"}


def test_broken_model_degrades_to_keywords(con, embedder):
    def boom(_):
        raise RuntimeError("no model")

    embedder.embed_query = boom
    hits = search.hybrid(con, "thyme", embedder)
    assert hits and {h["match"] for h in hits} == {"keyword"}


def test_no_searchable_term_returns_nothing(con, embedder):
    assert search.hybrid(con, "* - \"", embedder) == []


# -- related and hygiene ----------------------------------------------------

def test_related_excludes_self_and_linked(con):
    paths = [n["path"] for n in search.related(con, "Mechanics.md")]
    assert paths[0] == "Agricola.md"
    assert "Mechanics.md" not in paths and "Caylus.md" not in paths     # Caylus links here


def test_related_embeds_a_short_note_on_the_fly(indexer, vault, db_path, embedder):
    (vault / "Capture.md").write_text("meeple occupy", encoding="utf-8")
    indexer.scan()
    c = db.connect(db_path, readonly=True)
    assert search.related(c, "Capture.md", embedder)[0]["path"] != "Soup.md"
    assert search.related(c, "Capture.md", None) == []


def test_orphans_skip_hubs_and_daily(con):
    paths = {n["path"] for n in search.orphans(con, "Daily")}
    assert paths == {"Agricola.md", "Caylus.md"}


# -- API --------------------------------------------------------------------

@pytest.fixture
def client(cfg, indexer):  # noqa: F811
    with TestClient(create_app(cfg, indexer), base_url="https://testserver") as c:
        c.headers.update(BEARER)
        yield c


def test_search_route_reports_match_and_mode(client):
    body = client.get("/search", params={"q": "block spots"}).json()
    assert body["results"][0]["match"] == "semantic"
    assert client.get("/search", params={"q": "block spots", "mode": "kw"}).json()["count"] == 0
    assert client.get("/search", params={"q": "x", "mode": "nope"}).status_code == 422


def test_related_orphans_broken_routes(client):
    related = client.get("/related/Mechanics.md").json()
    assert related["notes"][0]["path"] == "Agricola.md" and related["notes"][0]["open_url"]
    assert client.get("/related/nope.md").status_code == 404
    assert client.get("/orphans").json()["count"] == 2
    assert client.get("/broken").json()["count"] == 0
    for url in ("/related/Mechanics.md", "/orphans", "/broken", "/note/Mechanics.md"):
        assert client.get(url, headers={"Authorization": BEARER["Authorization"],
                                        "Accept": "text/html", "HX-Request": "true"}).status_code == 200


def test_healthz_reports_vectors(client):
    body = client.get("/healthz").json()
    assert body["embed_model"] == "fake-v1" and body["embedded"] > 0 and body["pending"] == 0
    assert body["last_event"] is None


def test_reindex_is_queued_when_a_watcher_runs(cfg, indexer):  # noqa: F811
    watcher = Watcher(indexer)
    with TestClient(create_app(cfg, indexer, watcher), base_url="https://testserver") as c:
        r = c.post("/reindex", headers=BEARER)
    assert r.status_code == 202 and watcher._requested.is_set()


# -- watcher ----------------------------------------------------------------

class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def test_twenty_saves_cause_one_reembed(indexer, vault, embedder):
    clock = Clock()
    watcher = Watcher(indexer, debounce=5, clock=clock)
    watcher.step()                                        # startup catch-up
    embedder.docs.clear()
    path = vault / "Soup.md"
    for i in range(20):
        path.write_text(note(SOUP + f" Draft {i}."), encoding="utf-8")
        watcher.mark(str(path))
        clock.now += 1
        watcher.step()
    assert embedder.docs == []
    clock.now += 5
    watcher.step()
    assert len(embedder.docs) == 1 and "Draft 19" in embedder.docs[0]


def test_watcher_ignores_hidden_temp_and_conflict_files(indexer, vault):
    watcher = Watcher(indexer)
    for rel in (".obsidian/x.json", ".Soup.md.brain-tmp", "a.sync-conflict-1.md", "Templates/T.md"):
        watcher.mark(str(vault / rel))
    assert watcher.pending_events == 0


def wait_for(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_real_filesystem_events(vault, db_path, embedder):
    idx = Indexer(vault=vault, db_path=db_path, embedder=embedder)
    watcher = Watcher(idx, debounce=0.3)
    watcher.start()

    def has_vector(path):
        return count(db_path, "SELECT COUNT(*) FROM chunk_vec_state s JOIN chunks c ON c.id=s.chunk_id "
                              "WHERE c.note_path=?", path) > 0

    try:
        assert wait_for(lambda: has_vector("Soup.md"))
        (vault / "New").mkdir()
        (vault / "New/Note.md").write_text(note(WORKERS), encoding="utf-8")
        assert wait_for(lambda: has_vector("New/Note.md"))
        (vault / "New").rename(vault / "Moved")           # a folder move, not a file event
        assert wait_for(lambda: has_vector("Moved/Note.md") and not has_vector("New/Note.md"))
        (vault / "Moved/Note.md").unlink()
        assert wait_for(lambda: count(db_path, "SELECT COUNT(*) FROM notes WHERE path='Moved/Note.md'") == 0)
    finally:
        watcher.stop()
    assert_vectors_consistent(db_path)
