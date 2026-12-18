"""Long-running indexer task: filesystem events → debounced rescan → embeddings.

Started by `brain serve`, stopped with it. One thread does all background indexing.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .indexer import Indexer, is_excluded

log = logging.getLogger(__name__)

DEBOUNCE = 5.0            # quiet time per path: editors autosave, Syncthing writes then renames
BATCHES_PER_STEP = 4      # embed in slices, so edits are noticed during a long backfill
RETRY_SECONDS = 60.0      # after a failed embedding pass (model download, disk full…)
HEARTBEAT_SECONDS = 30.0
CHANGES = {"created", "modified", "deleted", "moved"}


class Watcher(FileSystemEventHandler):
    def __init__(self, indexer: Indexer, *, rescan_seconds: float = 3600,
                 debounce: float = DEBOUNCE, clock=time.monotonic):
        self.indexer = indexer
        self.rescan_seconds = rescan_seconds      # backstop for events that never arrive
        self.debounce = debounce
        self.last_event: float | None = None      # unix ts, for /healthz
        self._clock = clock
        self._pending: dict[str, float] = {}      # vault-relative path → last event
        self._lock = threading.Lock()
        self._requested = threading.Event()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._observer = None
        self._last_scan: float | None = None
        self._retry_at = 0.0
        self._beat_at: float | None = None
        self.paused = False                       # debug: SIGUSR1, to see the check go red

    # -- events (observer thread) ------------------------------------------

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.event_type not in CHANGES:
            return                                # opened/closed: our own reads raise these
        if event.is_directory and event.event_type == "modified":
            return
        for raw in (event.src_path, getattr(event, "dest_path", "")):
            if raw:
                self.mark(os.fsdecode(raw))

    def mark(self, raw: str) -> None:
        try:
            rel = Path(raw).relative_to(self.indexer.vault).as_posix()
        except ValueError:
            return
        if rel == "." or is_excluded(rel, self.indexer.exclude):
            return
        with self._lock:
            self._pending[rel] = self._clock()    # last write wins
        self.last_event = time.time()

    def request_reindex(self) -> None:
        self._requested.set()
        self._wake.set()

    def wake(self) -> None:
        self._wake.set()

    @property
    def pending_events(self) -> int:
        with self._lock:
            return len(self._pending)

    # -- the task ----------------------------------------------------------

    def step(self) -> bool:
        """One pass. True if there is more embedding to do right away."""
        if self.paused:
            return False
        now = self._clock()
        with self._lock:
            due = [p for p, t in self._pending.items() if now - t >= self.debounce]
            for p in due:
                del self._pending[p]
            hot = frozenset(self._pending)

        requested = self._requested.is_set()
        self._requested.clear()
        catch_up = self._last_scan is None
        if catch_up or requested or due or now - self._last_scan >= self.rescan_seconds:
            # A whole incremental scan, not per-file updates: deletes, renames, folder
            # moves and link re-resolution all take the same, already tested path.
            self.indexer.scan(verify=catch_up or requested)
            self._last_scan = now

        # After the scan on purpose: a scan that keeps failing must let the heartbeat go stale.
        if self._beat_at is None or now - self._beat_at >= HEARTBEAT_SECONDS:
            self.indexer.beat()
            self._beat_at = now

        if now < self._retry_at:
            return False
        try:
            done = self.indexer.embed_pending(max_batches=BATCHES_PER_STEP, skip=hot)
        except Exception:
            log.exception("Embedding failed; keyword search keeps working, retrying later")
            self._retry_at = now + RETRY_SECONDS
            return False
        return done > 0

    def _run(self) -> None:
        _lower_priority()
        while not self._stop.is_set():
            try:
                busy = self.step()
            except Exception:                     # one bad pass must not kill the task
                log.exception("Indexing pass failed")
                busy = False
            if not busy:
                self._wake.wait(1.0)
                self._wake.clear()

    def start(self) -> None:
        try:
            self._observer = Observer()
            self._observer.schedule(self, str(self.indexer.vault), recursive=True)
            self._observer.start()                # before the catch-up scan: no gap
        except OSError:
            log.exception("Cannot watch the vault (inotify limit?); falling back to polling")
            self._observer = None
            self.rescan_seconds = min(self.rescan_seconds, 300)
        self.indexer.beat()                       # no false alarm during the catch-up scan
        self._thread = threading.Thread(target=self._run, name="indexer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._observer:
            self._observer.stop()
            self._observer.join(timeout=5)
        if self._thread:
            self._thread.join(timeout=30)


def _lower_priority() -> None:
    """Niceness is per thread on Linux: indexing yields to the API and to voice capture."""
    if sys.platform.startswith("linux"):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except OSError:
            log.warning("Could not lower the indexer thread priority")
