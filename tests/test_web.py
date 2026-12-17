import pytest
from fastapi.testclient import TestClient

from brain_core.api import auth
from brain_core.config import Config
from brain_core.api.vault import read_note
from brain_core.api.web import create_app

PASSWORD = "correct horse battery staple"
TOKEN = "t" * 64
PASSWORD_HASH = auth.hash_password(PASSWORD)


@pytest.fixture
def cfg(vault, db_path):
    return Config(vault=vault, db=db_path, llm_enrich="cpu", llm_ask="cpu", api_host="127.0.0.1", api_port=8080, password_hash=PASSWORD_HASH,
                  secret_key="s" * 64, api_token=TOKEN, exclude=("Templates",))


@pytest.fixture
def app(cfg):
    app = create_app(cfg)
    app.state.indexer.scan()
    return app


@pytest.fixture
def anon(app):
    with TestClient(app, base_url="https://testserver", follow_redirects=False) as c:
        yield c


@pytest.fixture
def client(app):
    with TestClient(app, base_url="https://testserver", follow_redirects=False) as c:
        r = c.post("/login", data={"password": PASSWORD, "next": "/"})
        assert r.status_code == 303
        yield c


BEARER = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}


# -- auth -------------------------------------------------------------------

@pytest.mark.parametrize("method,url", [
    ("GET", "/"), ("GET", "/search?q=x"), ("GET", "/note/Ranking.md"), ("GET", "/inbox"),
    ("PATCH", "/note/Ranking.md"), ("POST", "/append/Ranking.md"), ("POST", "/append"),
    ("POST", "/reindex"), ("GET", "/media/03-Resources/Attachments/diagram.png"),
    ("GET", "/open/Ranking.md"),
])
def test_everything_requires_auth(anon, method, url):
    r = anon.request(method, url)
    assert r.status_code in (401, 303)
    if r.status_code == 303:
        assert r.headers["location"].startswith("/login?next=")


def test_json_unauthenticated_is_401(anon):
    r = anon.get("/search?q=x", headers={"Accept": "application/json"})
    assert r.status_code == 401


def test_wrong_bearer_token_rejected(anon):
    r = anon.get("/search?q=x", headers={"Authorization": "Bearer nope", "Accept": "application/json"})
    assert r.status_code == 401


def test_htmx_unauthenticated_redirects_client(anon):
    r = anon.get("/search?q=x", headers={"HX-Request": "true"})
    assert r.status_code == 401 and r.headers["HX-Redirect"] == "/login"


def test_healthz_is_public(anon):
    r = anon.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["notes"] == 4 and body["db_bytes"] > 0


def test_login_sets_hardened_cookie(anon):
    r = anon.post("/login", data={"password": PASSWORD, "next": "/inbox"})
    assert r.status_code == 303 and r.headers["location"] == "/inbox"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=lax" in cookie


def test_login_wrong_password(anon):
    assert anon.post("/login", data={"password": "nope"}).status_code == 401


def test_login_rejects_open_redirect(anon):
    r = anon.post("/login", data={"password": PASSWORD, "next": "//evil.example"})
    assert r.headers["location"] == "/"


def test_login_is_rate_limited(anon):
    codes = [anon.post("/login", data={"password": "nope"}).status_code for _ in range(6)]
    assert codes[:5] == [401] * 5 and codes[5] == 429
    # even the right password is refused while limited
    assert anon.post("/login", data={"password": PASSWORD}).status_code == 429


def test_tampered_cookie_rejected(anon):
    anon.cookies.set(auth.COOKIE, "forged.value.here", domain="testserver")
    assert anon.get("/").status_code == 303


def test_logout(client):
    client.post("/logout")
    client.cookies.clear()
    assert client.get("/").status_code == 303


# -- search -----------------------------------------------------------------

def test_search_json_for_bot(anon):
    r = anon.get("/search", params={"q": "perche", "limit": 5}, headers=BEARER)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1
    hit = body["results"][0]
    assert hit["path"] == "Italiano/Perché.md"
    assert hit["obsidian"].startswith("obsidian://open?vault=SecondBrain&file=Italiano%2FPerch")
    assert "<mark>" in hit["snippet"]
    assert hit["open_url"] == "/open/Italiano/Perch%C3%A9.md"


@pytest.mark.parametrize("q", ['"', '*', '-', 'NEAR', '" * - NEAR', '"unbalanced', 'a:b'])
def test_hostile_query_is_not_a_500(client, q):
    assert client.get("/search", params={"q": q}).status_code == 200


def test_search_html_full_page_and_htmx_partial(client):
    full = client.get("/search", params={"q": "ranking"})
    assert full.status_code == 200 and "<html" in full.text and "Ranking" in full.text
    partial = client.get("/search", params={"q": "ranking"}, headers={"HX-Request": "true"})
    assert "<html" not in partial.text and 'class="hits"' in partial.text


def test_home(client):
    r = client.get("/")
    assert r.status_code == 200 and "Inbox: 1" in r.text


def test_inbox_json(anon):
    body = anon.get("/inbox", headers=BEARER).json()
    assert body["count"] == 1 and body["notes"][0]["title"] == "2026-10-27 0900 Comprare latte"


# -- notes ------------------------------------------------------------------

def test_note_page_links_backlinks_broken(client):
    r = client.get("/note/Search Engines.md")
    assert r.status_code == 200
    assert 'href="/note/Ranking.md"' in r.text                 # wikilink → internal link
    assert 'class="broken-link"' in r.text                      # [[Missing Note]]
    assert "obsidian://open?vault=SecondBrain" in r.text
    r2 = client.get("/note/Ranking.md")
    assert "Backlinks" in r2.text and "/note/Search%20Engines.md" in r2.text


@pytest.mark.parametrize("url", [
    "/note/..%2f..%2fetc%2fpasswd", "/note/%2e%2e/%2e%2e/etc/passwd.md",
    "/note/..%2F..%2Foutside.md", "/note/.obsidian/workspace.md",
])
def test_traversal_over_http(client, url):
    assert client.get(url).status_code in (400, 404)


def test_open_redirects_to_obsidian(client):
    r = client.get("/open/Italiano/Perché.md")
    assert r.status_code == 302
    assert r.headers["location"] == "obsidian://open?vault=SecondBrain&file=Italiano%2FPerch%C3%A9"
    assert client.get("/open/../x.md").status_code in (400, 404)


def test_missing_note_404(client):
    assert client.get("/note/nope.md").status_code == 404


def test_patch_with_stale_hash_is_409(client, vault):
    r = client.patch("/note/Ranking.md", data={"body": "overwrite", "content_hash": "stale"})
    assert r.status_code == 409
    assert "Reciprocal" in (vault / "Ranking.md").read_text(encoding="utf-8")


def test_patch_htmx_conflict_is_a_fragment(client):
    r = client.patch("/note/Ranking.md", data={"body": "x", "content_hash": "stale"},
                     headers={"HX-Request": "true"})
    assert r.status_code == 409 and 'class="error"' in r.text


def test_patch_saves_and_reindexes(client, vault):
    _, h = read_note(vault / "Ranking.md")
    r = client.patch("/note/Ranking.md", data={"body": "# Ranking\n\nquokka facts\n", "content_hash": h},
                     headers={"Accept": "application/json"})
    assert r.status_code == 200
    assert r.json()["content_hash"] == read_note(vault / "Ranking.md")[1]
    hits = client.get("/search", params={"q": "quokka"}, headers={"Accept": "application/json"}).json()
    assert [x["path"] for x in hits["results"]] == ["Ranking.md"]
    # the old hash is now stale
    r2 = client.patch("/note/Ranking.md", data={"body": "again", "content_hash": h})
    assert r2.status_code == 409


def test_append_to_note(client, vault):
    r = client.post("/append/Ranking.md", data={"text": "wombat line"}, headers={"Accept": "application/json"})
    assert r.status_code == 200 and r.json()["line"].endswith("wombat line")
    assert (vault / "Ranking.md").read_text(encoding="utf-8").rstrip().endswith("wombat line")
    assert client.get("/search", params={"q": "wombat"}, headers={"Accept": "application/json"}).json()["count"] == 1


def test_append_htmx_rerenders_note_body(client):
    r = client.post("/append/Ranking.md", data={"text": "numbat"},
                    headers={"HX-Request": "true", "HX-Target": "note-body"})
    assert r.status_code == 200 and "numbat" in r.text and "<html" not in r.text


def test_append_daily_creates_note(client, vault):
    r = client.post("/append", data={"text": "daily thought"}, headers={"Accept": "application/json"})
    assert r.status_code == 200
    path = r.json()["path"]
    assert path.startswith("Daily/")
    text = (vault / path).read_text(encoding="utf-8")
    assert text.startswith("---\n") and "daily thought" in text


def test_append_empty_is_400(client):
    assert client.post("/append/Ranking.md", data={"text": "  "}).status_code == 400


def test_reindex(client):
    r = client.post("/reindex", headers={"Accept": "application/json"})
    assert r.status_code == 200 and r.json()["notes"] == 4


def test_media(client):
    r = client.get("/media/03-Resources/Attachments/diagram.png")
    assert r.status_code == 200 and r.content == b"PNGDATA"
    assert "sandbox" in r.headers["content-security-policy"]
    assert client.get("/media/Ranking.md").status_code == 404


def test_security_headers(client):
    h = client.get("/").headers
    assert "default-src 'self'" in h["content-security-policy"]
    assert h["x-frame-options"] == "DENY" and h["referrer-policy"] == "no-referrer"


def test_edit_page_carries_current_hash(client, vault):
    r = client.get("/note/Ranking.md", params={"edit": "1"})
    assert r.status_code == 200 and "<textarea" in r.text
    assert read_note(vault / "Ranking.md")[1] in r.text
    assert 'hx-patch="/note/Ranking.md"' in r.text
