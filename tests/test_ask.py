import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from brain_core import ask as rag
from brain_core.api.web import create_app
from brain_core.config import Config
from brain_core.llm import FakeLLM, GuardedLLM, LLMUnavailable
from brain_core.llm.ollama import OllamaLLM
from brain_core.search import db
from brain_core.search.query import any_term_query

TOKEN = "t" * 64
BEARER = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}


@pytest.fixture
def con(indexer, db_path):
    c = db.connect(db_path, readonly=True)
    yield c
    c.close()


def model(reply: str):
    fake = FakeLLM(reply)
    return GuardedLLM(fake), fake


def test_question_matches_on_any_meaningful_word(con):
    assert any_term_query("What is the ranking function?") == '"ranking" OR "function"'
    hits = rag.retrieve(con, "Which ranking function does the kitchen use?", None, 4)
    assert any(h["path"] == "Search Engines.md" for h in hits)


def test_answer_keeps_only_cited_sources_and_waits_for_the_device(con):
    llm, fake = model("BM25 is used [1].")
    result = rag.ask(con, llm, "ranking function BM25", None)
    assert result.found and [s.n for s in result.sources] == [1] and not result.uncited
    assert "[1] (" in fake.calls[0]["prompt"] and rag.NOT_FOUND in fake.calls[0]["system"]


def test_invented_and_missing_citations_are_flagged(con):
    assert rag.ask(con, model("Yes [9].")[0], "ranking", None).invalid == [9]
    assert rag.ask(con, model("Yes.")[0], "ranking", None).uncited


def test_not_in_the_vault(con):
    llm, fake = model("x")
    assert rag.ask(con, llm, "zzzqqq", None).answer == rag.NOT_FOUND
    assert not fake.calls                                   # nothing retrieved: model not called
    # "zzzqqq" is nowhere, so no passage line can back an extractive answer either
    said_no = rag.ask(con, model('"Not in the vault."')[0], "ranking zzzqqq", None)
    assert not said_no.found and said_no.sources == []


def test_context_drops_lowest_ranked_passages_to_fit():
    hits = [{"path": f"{i}.md", "title": str(i), "heading": None, "text": "x" * 600} for i in range(4)]
    kept, context = rag.fit(hits, 450)
    assert [h["path"] for h in kept] == ["0.md", "1.md"] and rag.estimate_tokens(context) <= 450
    kept, context = rag.fit(hits, 100)
    assert len(kept) == 1 and len(context) == 300


@pytest.fixture
def cfg(vault, db_path):
    return Config(vault=vault, db=db_path, llm_enrich="fake", llm_ask="fake", api_host="127.0.0.1",
                  api_port=8080, secret_key="s" * 64, api_token=TOKEN)


def client(cfg, llm):
    app = create_app(cfg, llm=llm)
    app.state.indexer.scan()
    return TestClient(app, base_url="https://testserver", follow_redirects=False)


def test_route_needs_auth(cfg):
    assert client(cfg, None).post("/ask", data={"question": "x"}).status_code == 401


def test_route_returns_answer_with_links(cfg):
    c = client(cfg, model("BM25 [1] <script>")[0])
    data = c.post("/ask", data={"question": "BM25"}, headers=BEARER).json()
    assert data["sources"][0]["obsidian"].startswith("obsidian://")
    html = c.post("/ask", data={"question": "BM25"},
                  headers={"Authorization": f"Bearer {TOKEN}", "HX-Request": "true"}).text
    assert "<script>" not in html and '">1</a>]' in html
    assert c.get("/ask", headers={"Authorization": f"Bearer {TOKEN}", "Accept": "text/html"}).status_code == 200


def test_route_reports_unavailable_model(cfg):
    class Down:
        def generate(self, *a, **kw):
            raise LLMUnavailable("connection refused")

    r = client(cfg, Down()).post("/ask", data={"question": "ranking"}, headers=BEARER)
    assert r.status_code == 503 and "connection refused" in r.json()["detail"]


@pytest.fixture
def ollama_server():
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            pieces = ["<think>hm</think>", "Ciao", " mondo"] if body["model"] == "m" else []
            self.send_response(200 if pieces else 404)
            self.end_headers()
            for piece in pieces:
                self.wfile.write(json.dumps({"message": {"content": piece}}).encode() + b"\n")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()


def test_ollama_backend(ollama_server):
    url, seen = ollama_server
    llm = OllamaLLM(url, "m")
    assert llm.generate("q", system="s", max_tokens=7) == "Ciao mondo"
    assert seen[0]["options"]["num_predict"] == 7 and seen[0]["options"]["num_ctx"] == 2048
    assert seen[0]["messages"][0] == {"role": "system", "content": "s"}
    with pytest.raises(LLMUnavailable):
        OllamaLLM(url, "missing").generate("q")


def test_ollama_not_running():
    with pytest.raises(LLMUnavailable):
        OllamaLLM("http://127.0.0.1:1", "m", timeout=2).generate("q")


HITS = [{"path": "a.md", "title": "Tea", "heading": "Brewing",
         "text": "Green tea is brewed at eighty degrees for two minutes."}]


def test_ground_adds_a_missing_citation_to_a_supported_sentence():
    assert rag.ground("Green tea is brewed for two minutes.", HITS) == "Green tea is brewed for two minutes [1]."


def test_ground_drops_unsupported_sentences():
    text = "Green tea is brewed for two minutes [1]. The moon landing happened in nineteen sixty nine [1]."
    assert rag.ground(text, HITS) == "Green tea is brewed for two minutes [1]."
    assert rag.ground("The moon landing happened in nineteen sixty nine.", HITS) == ""


def test_ground_leaves_short_sentences_alone():
    assert rag.ground("Yes.", HITS) == "Yes."


def test_a_refusal_is_not_found_even_with_a_citation(con):
    result = rag.ask(con, model("I am sorry, but I can't assist with that. [1]")[0], "ranking zzzqqq", None)
    assert not result.found and result.answer == rag.NOT_FOUND and result.sources == []


def test_a_refusal_falls_back_to_quoting_the_passage(con):
    result = rag.ask(con, model("Not in the vault.")[0], "ranking function BM25", None)
    assert result.found and result.extractive and not result.uncited
    assert "BM25" in result.answer and [s.n for s in result.sources]


def test_extract_stays_silent_when_nothing_matches():
    hits = [{"path": "a.md", "title": "Tea", "heading": None, "text": "Green tea is brewed for two minutes."}]
    assert rag.extract("What is the capital of Mongolia?", hits) is None
    assert rag.extract("How long is green tea brewed?", hits).extractive


def test_plain_flattens_a_fact_box():
    box = "> [!info] Scheda\n> **Giocatori:** 2-4 (best 4) \u00b7 **Durata:** 60 min\n\n| a | b |\n|---|---|\n| x | y |"
    assert rag.plain(box) == "Scheda\nGiocatori: 2-4 (best 4)\nDurata: 60 min\na; b\nx; y"
