# brain-core

The single always-on process behind a self-hosted Second Brain on a Raspberry Pi.
One modular monolith instead of many services: one config, one log stream, one LLM session, one device lock.

Two things stay separate processes on purpose: the Telegram capture
bot ([telegram-brain-bot](https://github.com/BeBeToS92/telegram-brain-bot)), because capture must survive anything else
being down, and the optional voice assistant (`brain-voice`, a future `src/brain_voice/` package in this repo), which is
a thin HTTP client of the core.

## Modules

| Module    | Role                                                                | Phase |
|-----------|---------------------------------------------------------------------|-------|
| `llm/`    | `LLM` protocol, `hailo` / `cpu` / `cloud` backends, one device lock | 5     |
| `search/` | SQLite FTS5 index, later `sqlite-vec` and RRF fusion                | 3, 4  |
| `api/`    | FastAPI: `/health`, `/search`, `/note`, `/ask`, `/ask/stream`       | 3+    |
| `jobs/`   | Scheduler: indexer rescan, enrich 04:00, digest 08:00               | 3, 5, 6 |

Rules: modules talk through narrow interfaces, jobs are plain functions, every job has a `--once` CLI entry, and
`brain.db` is disposable (the markdown vault is the only source of truth).

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest
brain serve              # API + scheduler
brain llm probe          # time to first token on the configured LLM backend
```

## Status

v0.3.0: scaffold plus the generic LLM layer.

- `llm/`: `LLM` protocol, one shared device lock (`GuardedLLM`: interactive callers wait, batch callers get
  `DeviceBusy`), `HailoLLM` (opened once, context cleared after every call), `FakeLLM`. The Hailo backend is written
  against the `hailo_platform.genai` API and tested only against a stand-in: it has not run on real hardware.
- `jobs/`: fixed-interval scheduler, started by `brain serve`. No jobs registered yet.
- `api/`: `/health` only.

Not built yet: `cpu` and `cloud` backends, the search index, enrich, `/ask`.
