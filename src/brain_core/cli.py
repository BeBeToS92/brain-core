from __future__ import annotations

import argparse
import json
import logging
import sys


def _serve(cfg) -> int:
    import uvicorn

    from .api import create_app
    from .jobs import Job, Scheduler
    from .llm import close_all
    from .search.indexer import Indexer

    cfg.require_web_secrets()
    cfg.db.parent.mkdir(parents=True, exist_ok=True)
    indexer = Indexer(vault=cfg.vault, db_path=cfg.db, exclude=cfg.exclude)
    # First tick runs immediately: full scan at startup, incremental rescans after.
    # Enrich and digest jobs are registered here as their phases land.
    scheduler = Scheduler([Job("reindex", cfg.rescan_seconds, indexer.scan)])
    scheduler.start()
    try:
        # One worker on purpose: one WAL writer, one scheduler, one LLM session. Proxy headers
        # are trusted from localhost only (tailscale serve) so rate limiting sees the real IP.
        uvicorn.run(create_app(cfg, indexer), host=cfg.api_host, port=cfg.api_port, workers=1,
                    proxy_headers=True, forwarded_allow_ips="127.0.0.1")
    finally:
        scheduler.stop()
        close_all()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run the API and scheduler")
    sub.add_parser("reindex", help="one full index scan, then exit (the job's --once entry)")

    llm = sub.add_parser("llm", help="LLM backend tools")
    llm_sub = llm.add_subparsers(dest="llm_cmd", required=True)
    probe = llm_sub.add_parser("probe", help="measure time-to-first-token on the configured backend (Phase 5 §5.1)")
    probe.add_argument("--backend", choices=["hailo", "fake"], default="hailo")
    probe.add_argument("--runs", type=int, default=5)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from .config import load_config

    cfg = load_config()
    if args.cmd == "serve":
        return _serve(cfg)
    if args.cmd == "reindex":
        from .search.indexer import Indexer

        cfg.db.parent.mkdir(parents=True, exist_ok=True)
        print(Indexer(vault=cfg.vault, db_path=cfg.db, exclude=cfg.exclude).scan())
        return 0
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
