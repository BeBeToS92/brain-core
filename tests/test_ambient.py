"""Phase 6: todos, conflicts, resurfacing, health checks, digest and their routes."""

import os
import random
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from brain_core import conflicts, health, resurface
from brain_core.api import vault as files
from brain_core.api.web import create_app
from brain_core.config import Config
from brain_core.jobs import digest
from brain_core.search import db, todos
from brain_core.search.indexer import Indexer
from brain_core.state import State

ROME = ZoneInfo("Europe/Rome")
TOKEN = "t" * 64
BEARER = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}
CONFLICT = "Ranking.sync-conflict-20261001-123456-ABCDEF.md"       # already in the fixture vault

TASKS = """---
title: Ark Nova
---
# Ark Nova

- [ ] buy sleeves 📅 2020-01-01
- [x] read the rules
- [ ] play it

```
- [ ] an example, not a task
```
"""


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def cfg(vault, db_path):
    return Config(vault=vault, db=db_path, llm_enrich="cpu", llm_ask="cpu", api_host="127.0.0.1",
                  api_port=8080, secret_key="s" * 64, api_token=TOKEN, embed_model="")


@pytest.fixture
def state(cfg):
    return State(cfg.state_path)


def write(vault, rel, text, age_days=0):
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    if age_days:
        stamp = time.time() - age_days * 86400
        os.utime(p, (stamp, stamp))
    return p


def index(cfg):
    idx = Indexer(vault=cfg.vault, db_path=cfg.db)
    idx.scan()
    idx.beat()
    return idx


# -- todos ------------------------------------------------------------------

def test_todos_skip_code_and_templates_and_record_lines(cfg):
    write(cfg.vault, "Ark Nova.md", TASKS)
    write(cfg.vault, "Templates/T.md", "- [ ] {{task}}\n")
    index(cfg)
    con = db.connect(cfg.db, readonly=True)
    rows = [tuple(r) for r in con.execute("SELECT note_path, line, text, done, due FROM todos ORDER BY line")]
    assert rows == [("Ark Nova.md", 6, "buy sleeves 📅 2020-01-01", 0, "2020-01-01"),
                    ("Ark Nova.md", 7, "read the rules", 1, None),
                    ("Ark Nova.md", 8, "play it", 0, None)]
    today = datetime(2026, 12, 18).date()
    assert todos.counts(con, today) == {"open": 2, "overdue": 1}
    group, = todos.open_by_note(con, today)
    assert group["title"] == "Ark Nova" and [i["overdue"] for i in group["items"]] == [True, False]
    con.close()


def test_todo_keys_are_stable_and_distinguish_duplicates():
    a = todos.extract("n.md", "- [ ] same\n- [ ] same\n")
    b = todos.extract("n.md", "\n\ntext\n- [ ] same\n- [x] same\n")
    assert a[0][0] != a[1][0] and [x[0] for x in a] == [x[0] for x in b]


def test_tick_task_keeps_crlf_and_refuses_a_changed_note(tmp_path):
    p = tmp_path / "n.md"
    p.write_bytes(b"a\r\n- [ ] one\r\n- [ ] two\r\n")
    files.tick_task(p, 3, "two", files.file_hash(p))
    assert p.read_bytes() == b"a\r\n- [ ] one\r\n- [x] two\r\n"
    with pytest.raises(files.Conflict):
        files.tick_task(p, 2, "one", "stale")
    with pytest.raises(files.Conflict):
        files.tick_task(p, 1, "one", files.file_hash(p))


# -- conflicts --------------------------------------------------------------

def test_find_and_describe_conflicts(cfg):
    write(cfg.vault, ".stversions/x.sync-conflict-20261001-000000-AAAAAAA.md", "old")
    write(cfg.vault, "Hand.sync-conflict-test.md", "made by hand\n")
    found = {c.original: c for c in conflicts.find(cfg.vault)}
    assert set(found) == {"Ranking.md", "Hand.md"}
    c = found["Ranking.md"]
    assert (c.device, c.when) == ("ABCDEF", "2026-10-01 12:34")
    info = conflicts.describe(cfg.vault, c)
    assert info["added"] == 1 and "+ranking conflict copy" in info["diff"]
    assert conflicts.describe(cfg.vault, found["Hand.md"])["missing"]


@pytest.mark.parametrize("keep", ["current", "conflict"])
def test_resolve_keeps_the_loser_and_commits(cfg, keep):
    git(cfg.vault, "init", "-q")
    write(cfg.vault, ".gitignore", "*.sync-conflict-*\n.stversions/\n")
    git(cfg.vault, "add", "-A")
    git(cfg.vault, "commit", "-qm", "base")
    note = cfg.vault / "Ranking.md"
    mine, theirs = note.read_bytes(), (cfg.vault / CONFLICT).read_bytes()
    c, = conflicts.find(cfg.vault)
    result = conflicts.resolve(cfg.vault, c.id, conflicts.describe(cfg.vault, c)["rev"], keep)
    assert not (cfg.vault / CONFLICT).exists()
    assert note.read_bytes() == (mine if keep == "current" else theirs)
    assert (cfg.vault / result["backup"]).read_bytes() == (theirs if keep == "current" else mine)
    if keep == "conflict":
        assert result["commit"] == "committed"
        assert "resolve sync conflict" in git(cfg.vault, "log", "-1", "--format=%s")
    else:
        assert result["commit"] == "nothing to commit"


def test_resolve_refuses_a_stale_diff(cfg):
    c, = conflicts.find(cfg.vault)
    rev = conflicts.describe(cfg.vault, c)["rev"]
    write(cfg.vault, "Ranking.md", "edited since\n")
    with pytest.raises(files.Conflict):
        conflicts.resolve(cfg.vault, c.id, rev, "conflict")
    assert (cfg.vault / CONFLICT).exists()


# -- resurfacing ------------------------------------------------------------

LONG = "# One\nA thought worth keeping, long enough to quote.\n# Two\nAnd a second section.\n"


def test_resurface_eligibility(cfg):
    for rel, text, age in [("Old.md", LONG, 200), ("Fresh.md", LONG, 10), ("Stub.md", "short\n", 200),
                           ("Daily/d.md", LONG, 200), ("00-Inbox/i.md", LONG, 200),
                           ("04-Archive/a.md", LONG, 200), ("Door.md", "---\ntype: moc\n---\n" + LONG, 200)]:
        write(cfg.vault, rel, text, age)
    index(cfg)
    con = db.connect(cfg.db, readonly=True)
    skip = ("Daily", "00-Inbox", "04-Archive")
    assert resurface.candidates(con, time.time(), skip) == ["Old.md"]
    card = resurface.card(con, "Old.md", None, skip)
    assert card["snippet"].startswith("A thought") and card["neighbour"] is None
    con.close()


def test_snooze_archive_and_one_pick_per_day(cfg, state):
    write(cfg.vault, "A.md", LONG, 200)
    write(cfg.vault, "B.md", LONG, 200)
    index(cfg)
    con = db.connect(cfg.db, readonly=True)
    now, day = time.time(), datetime(2026, 12, 18).date()
    rng = random.Random(1)
    first = resurface.pick(con, state, day, now, (), rng)
    state.mark_shown(first, now)
    state.mark_shown(first, now + 60)                               # /digest again: counted once
    assert state.resurface_rows()[first]["times"] == 1
    assert resurface.pick(con, state, day, now, (), rng) == first
    second = resurface.pick(con, state, day + timedelta(days=1), now, (), rng)
    assert {first, second} == {"A.md", "B.md"}                       # never-shown first

    resurface.act(state, con, resurface.note_id(first), "snoozed", now)
    resurface.act(state, con, resurface.note_id(second), "archived", now)
    rows = state.resurface_rows()
    assert not resurface.eligible(rows[first], now + 29 * resurface.DAY)
    assert resurface.eligible(rows[first], now + 31 * resurface.DAY)
    assert not resurface.eligible(rows[second], now + 1000 * resurface.DAY)
    assert resurface.act(state, con, "nope", "opened", now) is None
    con.close()


# -- health -----------------------------------------------------------------

@pytest.fixture
def repo(cfg, tmp_path):
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    git(cfg.vault, "init", "-q", "-b", "main")
    git(cfg.vault, "add", "-A")
    git(cfg.vault, "commit", "-qm", "base")
    git(cfg.vault, "remote", "add", "origin", str(bare))
    git(cfg.vault, "push", "-q", "origin", "main")
    return cfg


def test_snapshot_is_red_only_when_a_change_is_waiting(repo):
    later = time.time() + 10 * 3600
    assert not health.check_snapshot(repo, later).bad                # quiet vault
    write(repo.vault, "Ranking.md", "changed\n")
    assert health.check_snapshot(repo, later).bad


def test_unpushed_commits_go_red_and_recover(repo):
    cfg = replace(repo, push_grace_minutes=0)
    assert health.check_push(cfg, time.time()) == health.Check("push", "")
    write(cfg.vault, "New.md", "x\n")
    git(cfg.vault, "add", "-A")
    git(cfg.vault, "commit", "-qm", "local only")
    assert health.check_push(cfg, time.time() + 1).text == "⚠️ 1 commit unpushed"
    git(cfg.vault, "push", "-q", "origin", "main")
    assert not health.check_push(cfg, time.time()).bad


def test_index_and_scheduler_staleness(cfg, state):
    index(cfg)
    assert health.check_index(cfg, time.time()).text == "index live"
    assert health.check_index(cfg, time.time() + 7200).text == "⚠️ index 2h stale"
    assert not health.check_scheduler(state, time.time()).bad
    state.set("heartbeat_scheduler", str(time.time() - 3600))
    assert health.check_scheduler(state, time.time()).bad


def test_restic_age_and_failure(cfg, state, monkeypatch):
    cfg = replace(cfg, restic_env=cfg.db.parent / "restic.env")
    cfg.restic_env.write_text("export RESTIC_REPOSITORY='b2:x'\n# c\n", encoding="utf-8")
    seen = {}

    def fake(cmd, timeout=30, env=None):
        seen["repo"] = env["RESTIC_REPOSITORY"]
        return '[{"time": "2026-12-18T03:30:00.123456789+01:00"}]'

    monkeypatch.setattr(health, "_run", fake)
    taken = datetime(2026, 12, 18, 3, 30, tzinfo=ROME).timestamp()
    assert health.check_restic(cfg, taken + 6 * 3600 + 60).text == "restic 6h ago"
    assert health.check_restic(cfg, taken + 40 * 3600).bad
    assert seen["repo"] == "b2:x"
    monkeypatch.setattr(health, "_run", lambda *a, **k: "[]")
    assert health.Monitor(cfg, state)._restic_cached(taken, True).bad


def test_one_alert_per_transition(cfg, state):
    class Fake:
        def __init__(self):
            self.state, self.bad = state, True

        def checks(self):
            return [health.Check("index", "⚠️ index 2h stale" if self.bad else "index live", self.bad)]

    monitor, sent = Fake(), []

    def down(_):
        raise OSError("offline")

    with pytest.raises(OSError):
        health.alert_transitions(monitor, down)
    health.alert_transitions(monitor, sent.append)       # not recorded as sent, so retried
    health.alert_transitions(monitor, sent.append)
    monitor.bad = False
    health.alert_transitions(monitor, sent.append)
    health.alert_transitions(monitor, sent.append)
    assert sent == ["🔴 index 2h stale", "✅ recovered: index live"]


# -- digest -----------------------------------------------------------------

def test_quiet_day_is_short_and_noisy_day_lists_commands(cfg, state):
    (cfg.vault / CONFLICT).unlink()
    for p in cfg.vault.rglob("*.md"):
        stamp = time.time() - 5 * 86400         # not yesterday, too recent to resurface
        os.utime(p, (stamp, stamp))
    (cfg.vault / "00-Inbox/2026-10-27 0900 Comprare latte.md").unlink()
    index(cfg)
    monitor = health.Monitor(cfg, state)
    quiet = digest.build(cfg, monitor).text
    assert not any(x in quiet for x in ("Inbox", "conflict", "todo", "Yesterday", "Resurfaced"))

    now = datetime.now(ROME)
    yesterday = (now - timedelta(days=1)).replace(hour=12).timestamp()
    write(cfg.vault, "00-Inbox/v.md", "---\npolish: pending\ncaptured: 2020-01-01T10:00:00+01:00\n---\nx\n")
    write(cfg.vault, "Ranking.sync-conflict-20261001-123456-ABCDEF.md", "c\n")
    os.utime(write(cfg.vault, "Ark Nova.md", TASKS), (yesterday, yesterday))
    index(cfg)
    text = digest.build(cfg, monitor, now=now).text
    for expected in ("📥 Inbox: 1 — /inbox", "🎙️ 1 voice note unpolished", "✍️ Yesterday: 1 note touched",
                     "⚠️ 1 sync conflict — /conflicts", "☑️ 2 open todos (1 overdue) — /todo"):
        assert expected in text
    assert "digest partial" not in text


def test_broken_section_gives_a_partial_digest(cfg, state, monkeypatch):
    index(cfg)
    monkeypatch.setattr(digest.conflicts, "count", lambda _: 1 / 0)
    text = digest.build(cfg, health.Monitor(cfg, state)).text
    assert "📥 Inbox" in text and text.endswith("⚠️ digest partial")


def test_send_once_a_day_at_local_time_across_dst(cfg, state):
    index(cfg)
    monitor, sent = health.Monitor(cfg, state), []
    send = lambda _cfg, text, buttons: sent.append(text)
    run = lambda *t: digest.send_if_due(cfg, monitor, now=datetime(*t, tzinfo=ROME), send=send)
    assert not run(2027, 3, 27, 7, 59)
    assert run(2027, 3, 27, 8, 0)
    assert not run(2027, 3, 27, 9, 0)
    assert not run(2027, 3, 28, 7, 59)                 # clocks jumped forward overnight
    assert run(2027, 3, 28, 8, 0)
    assert len(sent) == 2


def test_failed_send_is_retried(cfg, state):
    index(cfg)
    monitor = health.Monitor(cfg, state)
    at = datetime(2026, 12, 18, 8, 0, tzinfo=ROME)

    def down(*_):
        raise OSError("offline")

    with pytest.raises(OSError):
        digest.send_if_due(cfg, monitor, now=at, send=down)
    assert not digest.send_if_due(cfg, monitor, now=at + timedelta(minutes=1), send=down)
    assert digest.send_if_due(cfg, monitor, now=at + timedelta(minutes=6), send=lambda *_: None)


# -- routes -----------------------------------------------------------------

@pytest.fixture
def client(cfg):
    write(cfg.vault, "Ark Nova.md", TASKS)
    app = create_app(cfg)
    app.state.indexer.scan()
    with TestClient(app, base_url="https://testserver") as c:
        yield c


def test_ambient_routes(client, cfg):
    health_ = client.get("/healthz").json()
    assert health_["status"] == "ok" and health_["conflicts"] == 1 and not health_["healthy"]
    assert client.get("/digest", headers={"Accept": "application/json"}).status_code == 401
    assert "/todo" in client.get("/digest", headers=BEARER).json()["text"]
    assert "count" in client.get("/yesterday", headers=BEARER).json()

    tasks = client.get("/todo", headers=BEARER).json()
    key = tasks["notes"][0]["items"][1]["key"]
    assert client.post(f"/todo/{key}/done", headers=BEARER).json()["already"] is False
    assert "- [x] play it" in (cfg.vault / "Ark Nova.md").read_text(encoding="utf-8")
    assert client.post(f"/todo/{key}/done", headers=BEARER).json()["already"] is True
    assert client.post("/todo/00000000/done", headers=BEARER).status_code == 404

    item, = client.get("/conflicts", headers=BEARER).json()["conflicts"]
    url = f"/conflicts/{item['id']}"
    assert client.post(url, data={"rev": "x", "keep": "current"}, headers=BEARER).status_code == 409
    ok = client.post(url, data={"rev": item["rev"], "keep": "current"}, headers=BEARER)
    assert ok.status_code == 200
    assert client.get("/conflicts", headers=BEARER).json()["count"] == 0
    assert client.post("/resurface/nope", data={"action": "opened"}, headers=BEARER).status_code == 404


def test_healthz_never_waits_for_restic(cfg, state, monkeypatch):
    monkeypatch.setattr(health, "check_restic", lambda *a: pytest.fail("restic was called"))
    checks = {c.name: c for c in health.Monitor(cfg, state).checks(cached_only=True)}
    assert checks["restic"] == health.Check("restic", "restic not checked yet")
