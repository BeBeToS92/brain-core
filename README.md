# brain-core

The single always-on process behind a self-hosted Second Brain on a Raspberry Pi.
One modular monolith instead of many services: one config, one log stream, one LLM session, one device lock.

Two things stay separate processes on purpose: the Telegram capture
bot ([telegram-brain-bot](https://github.com/BeBeToS92/telegram-brain-bot)), because capture must survive anything else
being down, and the optional voice assistant (`brain-voice`, a future `src/brain_voice/` package in this repo), which is
a thin HTTP client of the core.

## Modules

| Module                             | Role                                                                                      | Phase |
|------------------------------------|-------------------------------------------------------------------------------------------|-------|
| `search/`                          | FTS5 + `sqlite-vec` index, embeddings, RRF (`db`, `indexer`, `query`, `embed`, `watcher`) | 3, 4  |
| `api/`                             | FastAPI: HTML (Jinja2 + HTMX) and JSON behind one auth layer                              | 3+    |
| `llm/`                             | `LLM` protocol, `hailo` / `cpu` / `cloud` backends, one device lock                       | 5     |
| `jobs/`                            | Scheduler and the 08:00 `digest` (enrich later)                                           | 5, 6  |
| `health`, `conflicts`, `resurface` | Health checks and alerts, sync conflicts, the daily old note                              | 6     |

Rules: modules talk through narrow interfaces, jobs are plain functions, every job has a `--once` CLI entry, and
`brain.db` is disposable (the markdown vault is the only source of truth). The pure layers (`search/indexer`,
`search/query`, `api/render`, `api/vault`, `api/auth`) import no FastAPI, so their tests run without a server.

## Run

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                              # then fill in the secrets below
pytest
brain serve              # API + indexer task (catch-up scan, then filesystem events)
brain index --progress   # catch up index and vectors, then exit (resumable)
brain ask "question"     # answer from the vault, with sources
brain llm probe          # time to first token on the configured LLM backend
brain digest [--send]    # today's digest
brain health             # run the health checks; exit 1 if any is red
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

| Route                     | Purpose                                                                   |
|---------------------------|---------------------------------------------------------------------------|
| `GET /healthz`            | Note count, last scan, DB size, health checks, conflicts (public)         |
| `GET /digest`             | Today's digest: `text` and `buttons`                                      |
| `GET /yesterday`          | Notes touched yesterday                                                   |
| `GET /conflicts`          | Sync conflicts with their diff                                            |
| `POST /conflicts/{id}`    | Form `rev`, `keep=current\|conflict`; **409** if either side changed      |
| `GET /todo`               | Open checkboxes, grouped by note                                          |
| `POST /todo/{key}/done`   | Tick one box                                                              |
| `POST /resurface/{id}`    | Form `action=opened\|snoozed\|archived`                                   |
| `GET /`                   | Search box, recent notes, inbox count                                     |
| `GET /search?q=&limit=`   | Hybrid results, one per note; `&mode=kw\|vec\|hybrid` for debugging       |
| `GET /ask`, `POST /ask`   | Question page; answer from the vault with cited sources (form `question`) |
| `GET /related/{path}`     | Nearest notes not already linked                                          |
| `GET /orphans`, `/broken` | Link hygiene lists                                                        |
| `GET /inbox`              | Inbox count and newest notes                                              |
| `GET /note/{path}`        | Rendered note, backlinks, broken links                                    |
| `PATCH /note/{path}`      | Save the full body; **409** if `content_hash` is stale                    |
| `POST /append[/{path}]`   | Append a line to the daily note or the given note                         |
| `GET /open/{path}`        | Redirect to `obsidian://open?...`                                         |
| `GET /media/{path}`       | Vault images and attachments                                              |
| `POST /reindex`           | Queue a full verify scan (202)                                            |

Every client-supplied path goes through `api/vault.py` (`safe_path` and friends), which blocks `../`, absolute paths
and symlink escapes. Writes are atomic (temp file, then rename).

## Digest and health

At 08:00 (`BRAIN_TIMEZONE`) the core sends one Telegram message: inbox, voice notes left unpolished, yesterday's
activity, sync conflicts, open todos, one old note resurfaced, and a health line. Sections with nothing to say are
absent. A Pi that was off at 08:00 sends when it is back.

Health checks: age of the last git snapshot (red only if a change is waiting), unpushed commits, age of the last restic
snapshot, indexer and scheduler heartbeats. A check turning red (or recovering) sends one message at once. "Is the core
alive" is checked by the bot's watchdog, from outside.

`state.db` (next to `brain.db`) holds snoozed and archived notes and what was already sent. It cannot be rebuilt.

On the Pi, the service user needs:

- `TELEGRAM_BOT_TOKEN` and `BRAIN_TELEGRAM_CHAT_ID` in `/etc/brain/core.env`;
- to read the vault repository: `sudo git config --system --add safe.directory /srv/brain/vault`;
- write access to the vault and its `.git`, to resolve conflicts, commit them and tick todos;
- read access to the restic env file named by `BRAIN_RESTIC_ENV`;
- a snapshot script that pushes even when there is nothing new to commit, or a commit made by the core waits for the
  next edit and is reported as unpushed.

To see a check go red: `sudo systemctl kill -s USR1 --kill-who=main brain-core` pauses the indexer (again to resume);
lower the `BRAIN_*_MAX_*` thresholds for the others.

## Semantic search

`all-MiniLM-L6-v2` on ONNX Runtime (no PyTorch), downloaded once into `models/` next to the database. FTS5 (BM25)
and vector results are fused with Reciprocal Rank Fusion, and each hit is marked `keyword`, `semantic` or `both`.
`BRAIN_EMBED_MODEL=off` gives keyword search only; changing the model re-embeds everything.
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` is better for Italian and cross-language queries.

On the Pi, raise the watch limit (`deploy/40-inotify.conf`) and do the first backfill with the service stopped:

```bash
sudo systemctl stop brain-core
sudo -u brain sh -c 'set -a; . /etc/brain/core.env; /srv/brain/venv/bin/brain index --progress'
sudo systemctl start brain-core
```

## Status

Local development, no deployed instance yet. Phase 3 (search and web) is ported from the former `brain-api` repo and
tested; smoke-tested against a real vault of 98 notes (indexed in about 0.5 s).

- `search/` + `api/`: FTS5 index with incremental rescan and a wikilink graph, accent-insensitive BM25 search,
  rendered notes with backlinks, guarded edits, append, password and bearer auth with login rate limiting.
- Phase 4: hybrid search, `/related`, `/orphans`, `/broken`, filesystem watcher (179 tests, 1 skipped).
- Phase 6: digest, health alerts, conflicts, todos, resurfacing. Tested locally, not yet on the Pi; nothing has been
  sent to a real chat.
- `llm/`: `LLM` protocol, one shared device lock (`GuardedLLM`: interactive callers wait, batch callers get
  `DeviceBusy`), `HailoLLM` (opened once, context cleared after every call), `FakeLLM`. The Hailo backend is written
  against the `hailo_platform.genai` API and tested only against a stand-in: it has not run on real hardware.

- `/ask` (Phase 5): 4 passages fused from an any-term keyword query and vector search, trimmed to the context budget,
  citations checked. Needs `ollama` (desktop or `hailo-ollama`) or `hailo`.

Not built yet: `cpu` and `cloud` backends, enrich (Phase 5), streaming answers, deployment to the Pi.
