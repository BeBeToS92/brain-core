from __future__ import annotations

import argparse
import json
import logging
import sys


def _serve(cfg) -> int:
    import uvicorn

    from .api import create_app
    from .jobs import Scheduler
    from .llm import close_all

    # Jobs (indexer rescan, enrich, digest) are registered here as their phases land.
    scheduler = Scheduler([])
    scheduler.start()
    try:
        uvicorn.run(create_app(), host=cfg.api_host, port=cfg.api_port)
    finally:
        scheduler.stop()
        close_all()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run the API and scheduler")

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
