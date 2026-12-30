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
| `llm/`                             | `LLM` protocol, `hailo` / `ollama` backends (`cpu`, `cloud` to come), one device lock    | 5     |
| `ask`                              | `/ask`: retrieval, prompt, grounding checks, extractive fallback                          | 5     |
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

## Ask

`POST /ask`, the `/ask` page, `brain ask "..."` and the bot's `/ask` all go through `ask.py`. A small model (1.5 B on the
Hailo-10H) is unreliable, so the code does what it can and only asks the model to phrase the answer:

- **Retrieval.** Passages (not notes) from an any-term keyword query fused with vector search. If the question names a
  note ("Galaxy Trucker", "Heat: Pedal to the Metal"), that note's opening passage (its fact box) is always included
  and the context is limited to that note, so a neighbour's facts cannot leak into the answer. A single common word
  only counts as a name if it is written like the title ("Ranking", not "ranking").
- **No model call** when a proper noun in the question appears in no retrieved passage ("Who designed Catan?"). The
  answer is "Not in the vault.".
- **Context.** Markdown is flattened to plain `Key: value` lines (fact boxes, tables, callouts) and trimmed to the
  token budget by dropping the lowest-ranked passages.
- **Grounding, in code.** Every sentence of the answer is checked against the excerpts: unsupported sentences, invented
  figures or number words ("da due a quattordici" when the note says 2-4) are dropped; missing or wrong citations
  are fixed; refusals (even translated ones) count as "not found".
- **Extractive fallback.** If the model refuses or nothing it wrote survives, the lines that best match the question
  are quoted verbatim, with citations, and the answer is marked `extractive: true`.

The JSON answer is `answer`, `found`, `sources` (only the passages it cites), `invalid` (cited numbers that do not
exist), `uncited` and `extractive`.

Settings (`.env.example`): `BRAIN_LLM_ASK`, `BRAIN_OLLAMA_URL`, `BRAIN_OLLAMA_MODEL`, `BRAIN_CONTEXT_TOKENS`,
`BRAIN_ASK_CHUNKS`, `BRAIN_ASK_MAX_TOKENS`.

On the Pi the model is served by `hailo-ollama` (port 8000, model `qwen2.5-instruct:1.5b`) and `brain-core` is its only
client. `hailo-ollama` unloads an idle model after about 5 minutes and reloading takes about 12 s, so requests send
`keep_alive: -1` and `brain serve` loads the embedder and the model in a background thread at startup. It answers one
request at a time, so a request that times out can leave work queued behind it; restart `hailo-ollama` if answers stall.
`llama3.2:3b` also ran, but was slower and no better on this vault.

`scripts/ask_eval.py` is the quality check: 35 questions (English and Italian, answerable, absent and
near-miss) judged on the cited source and a key fact in the answer, not just on having a citation. Run it from the
repo with `.env` loaded after any change to the prompt, the model or `ask.py`.

```bash
python scripts/ask_eval.py --recall   # no model: does the context hold the fact? (retrieval quality)
python scripts/ask_eval.py --it       # only the Italian questions
python scripts/ask_eval.py --fails    # print only the failures
```

## Status

Running on a Raspberry Pi 5 with a Hailo-10H, serving the model through `hailo-ollama`. The `hailo` backend (the
`hailo_platform` Python wheel) is not what runs there: the service venv does not see the system package, and the
Ollama-compatible route needs no wheel. Phase 3 (search and web) is ported from the former `brain-api` repo.

- `search/` + `api/`: FTS5 index with incremental rescan and a wikilink graph, accent-insensitive BM25 search,
  rendered notes with backlinks, guarded edits, append, password and bearer auth with login rate limiting.
- Phase 4: hybrid search, `/related`, `/orphans`, `/broken`, filesystem watcher.
- Phase 6: digest, health alerts, conflicts, todos, resurfacing. Tested locally, not yet on the Pi; nothing has been
  sent to a real chat.
- `llm/`: `LLM` protocol, one shared device lock (`GuardedLLM`: interactive callers wait, batch callers get
  `DeviceBusy`), `OllamaLLM` (HTTP, the one in use), `HailoLLM` (written against the `hailo_platform.genai` API, tested
  only against a stand-in, never run on hardware), `FakeLLM`.
- `/ask` (Phase 5): see Ask above. Cold start is covered by the warm-up and `keep_alive`; a warm answer takes 5 to 25 s
  on the 1.5 B model.

Not built yet: `cpu` and `cloud` backends, enrich (Phase 5), streaming answers.

Eval score today: 26 of 35 (context recall 14 of 14 on the answerable English questions). Known limits of the 1.5 B
model: it can misread "how many / how big" questions, gives the what without the why on some "why" questions, and
answers some Italian questions in English or garbles Italian words ("interauzione"). An Italian prompt plus a filter
for words found nowhere in the vault was tried and scored worse (20 of 35), because the model refuses more often with
an Italian prompt; Italian answer quality is open work.
