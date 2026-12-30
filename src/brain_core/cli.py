from __future__ import annotations

import argparse
import json
import logging
import sys
import time


def _indexer_embedder(cfg):
    from .search.embed import FastEmbedder

    return (FastEmbedder(cfg.embed_model, cfg.model_cache, cfg.embed_threads)
            if cfg.embed_model else None)


def _indexer(cfg):
    from .search.indexer import Indexer

    cfg.db.parent.mkdir(parents=True, exist_ok=True)
    return Indexer(vault=cfg.vault, db_path=cfg.db, exclude=cfg.exclude, embedder=_indexer_embedder(cfg))


def _index(cfg, force: bool, progress: bool) -> int:
    """Catch the index up and exit. Safe to interrupt: the next run resumes."""
    indexer = _indexer(cfg)
    print(indexer.scan(force=force, verify=True), flush=True)
    started = time.perf_counter()

    def report(done: int, total: int) -> None:
        rate = done / max(time.perf_counter() - started, 1e-9)
        print(f"\rembedding {done}/{total} chunks ({rate:.0f}/s)", end="", flush=True)

    count = indexer.embed_pending(progress=report if progress else None)
    if progress and count:
        print()
    print(f"embedded {count} chunks in {time.perf_counter() - started:.1f}s")
    return 0


def _ask(cfg, question: str) -> int:
    from . import ask as rag
    from .llm import LLMUnavailable, close_all, get_llm
    from .search import db

    if not cfg.db.exists():
        raise SystemExit(f"No index at {cfg.db}: run `brain index` first")
    con = db.connect(cfg.db, readonly=True)
    try:
        result = rag.ask(con, get_llm(cfg.llm_ask, cfg), question, _indexer_embedder(cfg),
                         chunks=cfg.ask_chunks, context_tokens=cfg.context_tokens,
                         max_tokens=cfg.ask_max_tokens)
    except (LLMUnavailable, NotImplementedError) as e:
        raise SystemExit(f"The model is not available: {e}") from e
    finally:
        con.close()
        close_all()
    print(result.answer)
    for s in result.sources:
        print(f"  [{s.n}] {s.path}" + (f" › {s.heading}" if s.heading else ""))
    if result.invalid:
        print(f"  warning: cites sources that don't exist: {result.invalid}")
    if result.uncited:
        print("  warning: no citations, treat with suspicion")
    return 0


def _monitor(cfg):
    from .health import Monitor
    from .state import State

    return Monitor(cfg, State(cfg.state_path))


def _scheduler(cfg, monitor, indexer):
    from . import health, notify
    from .jobs import Job, Scheduler, digest

    # The heartbeat goes stale if this thread dies or one of the jobs hangs.
    jobs = [Job("heartbeat", 30, lambda: monitor.state.set("heartbeat_scheduler", str(time.time())))]
    if notify.configured(cfg):
        jobs += [
            Job("digest", 60, lambda: digest.send_if_due(cfg, monitor, indexer.embedder)),
            Job("health", 300, lambda: health.alert_transitions(monitor, lambda t: notify.send(cfg, t))),
        ]
    else:
        logging.getLogger(__name__).warning(
            "No Telegram token or chat id: the digest and health alerts are off")
        jobs.append(Job("health", 300, monitor.checks))     # keeps /healthz current
    return Scheduler(jobs)


def _debug_pause(watcher) -> None:
    """`kill -USR1` pauses and resumes the indexer, to see `index stale` for real."""
    import signal

    if not hasattr(signal, "SIGUSR1"):
        return

    def toggle(*_):
        watcher.paused = not watcher.paused
        logging.getLogger(__name__).warning("Indexer %s", "PAUSED" if watcher.paused else "resumed")

    signal.signal(signal.SIGUSR1, toggle)


def _digest(cfg, send: bool) -> int:
    from . import notify
    from .jobs import digest

    _indexer(cfg)                       # creates brain.db if it is missing
    monitor = _monitor(cfg)
    result = digest.build(cfg, monitor, _indexer_embedder(cfg))
    print(result.text)
    if send:
        notify.send(cfg, result.text, result.buttons)
        digest.mark_delivered(monitor, result)
    return 0


def _health(cfg) -> int:
    checks = _monitor(cfg).checks(fresh=True)
    for c in checks:
        print(f"{'RED ' if c.bad else 'ok  '} {c.name:10} {c.text}")
    return int(any(c.bad for c in checks))


def _warm_up(cfg, indexer) -> None:
    """Pay the cold-start costs at startup: load the model onto the accelerator and the embedder.

    Best effort and off the request path: a failure only means the first /ask is slow again.
    """
    log = logging.getLogger("brain_core.warmup")
    started = time.perf_counter()
    try:
        if indexer.embedder is not None:
            indexer.embedder.embed_query("warm up")
        if cfg.llm_ask in ("ollama", "hailo"):
            from .llm import get_llm

            get_llm(cfg.llm_ask, cfg).generate("ok", max_tokens=1, temperature=0.0, interactive=True)
        log.info("warm-up done in %.1fs", time.perf_counter() - started)
    except Exception as e:                                  # noqa: BLE001 - never block or crash startup
        log.warning("warm-up skipped: %s", e)


def _serve(cfg) -> int:
    import threading

    import uvicorn

    from .api import create_app
    from .llm import close_all
    from .search.watcher import Watcher

    cfg.require_web_secrets()
    indexer = _indexer(cfg)
    # Indexing is its own long-running task: catch-up scan, then filesystem events.
    watcher = Watcher(indexer, rescan_seconds=cfg.rescan_seconds)
    watcher.start()
    _debug_pause(watcher)
    monitor = _monitor(cfg)
    scheduler = _scheduler(cfg, monitor, indexer)
    scheduler.start()
    threading.Thread(target=_warm_up, args=(cfg, indexer), name="warm-up", daemon=True).start()
    try:
        # One worker on purpose: one WAL writer, one scheduler, one LLM session. Proxy headers
        # are trusted from localhost only (tailscale serve) so rate limiting sees the real IP.
        uvicorn.run(create_app(cfg, indexer, watcher, monitor=monitor), host=cfg.api_host, port=cfg.api_port, workers=1,
                    proxy_headers=True, forwarded_allow_ips="127.0.0.1")
    finally:
        scheduler.stop()
        watcher.stop()
        close_all()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run the API and the indexer task")
    index = sub.add_parser("index", aliases=["reindex"], help="catch up the index and vectors, then exit")
    index.add_argument("--rebuild", action="store_true",
                       help="check every file and embed whatever lacks a vector (this is also the default)")
    index.add_argument("--force", action="store_true", help="re-chunk and re-embed everything")
    index.add_argument("--progress", action="store_true")

    ask = sub.add_parser("ask", help="answer a question from the vault (Phase 5 /ask)")
    ask.add_argument("question", nargs="+")

    dig = sub.add_parser("digest", help="print today's digest (Phase 6)")
    dig.add_argument("--send", action="store_true", help="also send it to Telegram")
    sub.add_parser("health", help="run the health checks now; exit 1 if any is red")

    llm = sub.add_parser("llm", help="LLM backend tools")
    llm_sub = llm.add_subparsers(dest="llm_cmd", required=True)
    probe = llm_sub.add_parser("probe", help="measure time-to-first-token on the configured backend (Phase 5 §5.1)")
    probe.add_argument("--backend", choices=["hailo", "ollama", "fake"], default="hailo")
    probe.add_argument("--runs", type=int, default=5)

    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")        # emoji on a legacy Windows console
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):               # model download chatter
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from .config import load_config

    cfg = load_config()
    if args.cmd == "serve":
        return _serve(cfg)
    if args.cmd in ("index", "reindex"):
        return _index(cfg, args.force, args.progress)
    if args.cmd == "digest":
        return _digest(cfg, args.send)
    if args.cmd == "health":
        return _health(cfg)
    if args.cmd == "ask":
        return _ask(cfg, " ".join(args.question))
    if args.cmd == "llm" and args.llm_cmd == "probe":
        from .llm import close_all, get_llm
        from .llm.hailo import probe as run_probe

        llm_ = get_llm(args.backend, cfg)
        try:
            print(json.dumps(run_probe(llm_, runs=args.runs), indent=2))
        finally:
            close_all()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
