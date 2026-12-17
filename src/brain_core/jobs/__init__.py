"""A tiny in-process scheduler: fixed-interval jobs on one background thread.

Jobs are plain functions. Each also has a `--once` CLI entry, so the scheduler is never the
only way to run one. A job that raises is logged and tried again on its next tick.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)


@dataclass
class Job:
    name: str
    every_seconds: float
    fn: Callable[[], object]
    last_run: float | None = field(default=None, init=False)


class Scheduler:
    def __init__(self, jobs: list[Job], *, clock: Callable[[], float] = time.monotonic):
        self.jobs = jobs
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self) -> None:
        now = self._clock()
        for job in self.jobs:
            if job.last_run is not None and now - job.last_run < job.every_seconds:
                continue
            job.last_run = now
            try:
                job.fn()
            except Exception:
                log.exception("job %s failed", job.name)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.tick()
                self._stop.wait(1.0)

        self._thread = threading.Thread(target=loop, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
