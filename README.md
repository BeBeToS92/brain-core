# brain-core

The single always-on process behind a self-hosted Second Brain on a Raspberry Pi.
One modular monolith instead of many services: one config, one log stream, one LLM session, one device lock.

Two things stay separate processes on purpose: the Telegram capture
bot ([telegram-brain-bot](https://github.com/BeBeToS92/telegram-brain-bot)), because capture must survive anything else
being down, and the optional voice assistant (`brain-voice`, a future `src/brain_voice/` package in this repo), which is
a thin HTTP client of the core.

## Modules

| Module    | Role                                                                          | Phase   |
|-----------|-------------------------------------------------------------------------------|---------|
| `search/` | SQLite FTS5 index (`db`, `indexer`, `query`); later `sqlite-vec` and RRF      | 3, 4    |
| `api/`    | FastAPI: HTML (Jinja2 + HTMX) and JSON behind one auth layer                  | 3+      |
| `llm/`    | `LLM` protocol, `hailo` / `cpu` / `cloud` backends, one device lock           | 5       |
| `jobs/`   | Scheduler: index rescan (every 5 min), later enrich 04:00, digest 08:00       | 3, 5, 6 |

Rules: modules talk through narrow interfaces, jobs are plain functions, every job has a `--once` CLI entry, and
`brain.db` is disposable (the markdown vault is the only source of truth). The pure layers (`search/indexer`,
`search/query`, `api/render`, `api/vault`, `api/auth`) import no FastAPI, so their tests run without a server.

## Run

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                              # then fill in the secrets below
pytest
brain serve              # API + scheduler (full scan at startup, rescan every 5 min)
brain reindex            # one scan, then exit
brain llm probe          # time to first token on the configured LLM backend
```

`brain serve` refuses to start without three secrets:

```bash
python -c "from argon2 import PasswordHasher; print(PasswordHasher().hash(input()))"   # BRAIN_PASSWORD_HASH
openssl rand -hex 32                                                                    # BRAIN_SECRET_KEY, again for BRAIN_API_TOKEN
```

For local development over plain http set `BRAIN_COOKIE_SECURE=false`. `BRAIN_DB` must live outside the vault.
All options are in `.env.example`; production values go in `/etc/brain/core.env` (mode 0600), loaded by
`deploy/brain-core.service`.

## HTTP API

Everything except `/healthz` and `/login` needs the session cookie (browser) or `Authorization: Bearer
$BRAIN_API_TOKEN` (the Telegram bot). Send `Accept: application/json` for JSON.

| Route                       | Purpose                                                              |
|-----------------------------|----------------------------------------------------------------------|
| `GET /healthz`              | Note count, last scan, DB size (public)                              |
| `GET /`                     | Search box, recent notes, inbox count                                |
| `GET /search?q=&limit=`     | Ranked results, one per note, with snippets                          |
| `GET /inbox`                | Inbox count and newest notes                                         |
| `GET /note/{path}`          | Rendered note, backlinks, broken links                               |
| `PATCH /note/{path}`        | Save the full body; **409** if `content_hash` is stale               |
| `POST /append[/{path}]`     | Append a line to the daily note or the given note                    |
| `GET /open/{path}`          | Redirect to `obsidian://open?...`                                    |
| `GET /media/{path}`         | Vault images and attachments                                         |
| `POST /reindex`             | Force a scan                                                         |

Every client-supplied path goes through `api/vault.py` (`safe_path` and friends), which blocks `../`, absolute paths
and symlink escapes. Writes are atomic (temp file, then rename).

## Status

Local development, no deployed instance yet. Phase 3 (search and web) is ported from the former `brain-api` repo and
tested (152 tests, 1 skipped); smoke-tested against a real vault of 98 notes (indexed in about 0.5 s).

- `search/` + `api/`: FTS5 index with incremental rescan and a wikilink graph, accent-insensitive BM25 search,
  rendered notes with backlinks, guarded edits, append, password and bearer auth with login rate limiting.
- `jobs/`: fixed-interval scheduler started by `brain serve`; one job registered (`reindex`).
- `llm/`: `LLM` protocol, one shared device lock (`GuardedLLM`: interactive callers wait, batch callers get
  `DeviceBusy`), `HailoLLM` (opened once, context cleared after every call), `FakeLLM`. The Hailo backend is written
  against the `hailo_platform.genai` API and tested only against a stand-in: it has not run on real hardware.

Not built yet: semantic search (Phase 4), `cpu` and `cloud` backends, enrich, `/ask` (Phase 5), deployment to the Pi.
