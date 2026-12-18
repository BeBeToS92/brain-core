"""The checks for failures that are otherwise completely silent.

Each check returns text for the digest footer and whether it is red. A check that cannot run
is red, never silently green.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from .config import Config
from .search import db
from .state import State

log = logging.getLogger(__name__)

SCHEDULER_MAX_AGE = 600.0
CACHE_SECONDS = 60.0
RESTIC_TTL_OK, RESTIC_TTL_BAD = 1800.0, 300.0       # each real check is a round trip off-site


@dataclass(frozen=True)
class Check:
    name: str
    text: str           # "" = nothing worth saying
    bad: bool = False


def human(seconds: float) -> str:
    seconds = max(seconds, 0)
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 48 * 3600:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"


def _run(cmd: list[str], timeout: float = 30, env: dict | None = None) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, env=env)
    if done.returncode:
        raise OSError(f"{cmd[0]} exited {done.returncode}: {done.stderr.strip()[:500]}")
    return done.stdout


def _git(cfg: Config, *args: str) -> str:
    # --no-optional-locks: never race the snapshot timer for the git index.
    return _run(["git", "--no-optional-locks", "-C", str(cfg.vault), *args])


def check_snapshot(cfg: Config, now: float) -> Check:
    age = now - int(_git(cfg, "log", "-1", "--format=%ct").strip())
    text = f"snapshot {human(age)} ago"
    limit = cfg.snapshot_max_hours * 3600
    if age <= limit:
        return Check("snapshot", text)
    # A quiet vault has nothing to commit. It is only broken if a change is waiting.
    entries = _git(cfg, "status", "--porcelain", "-z", "--no-renames", "-uall").split("\0")
    for entry in filter(None, entries):
        try:
            waiting = now - (cfg.vault / entry[3:]).stat().st_mtime
        except OSError:
            continue                                    # a deletion has no mtime
        if waiting > min(3600, limit):
            return Check("snapshot", f"⚠️ {text}, changes uncommitted", True)
    return Check("snapshot", text)


def check_push(cfg: Config, now: float) -> Check:
    upstream = cfg.git_upstream or "origin/" + _git(cfg, "symbolic-ref", "--short", "HEAD").strip()
    stamps = _git(cfg, "log", "--format=%ct", f"{upstream}..HEAD").split()
    if not stamps or now - min(map(int, stamps)) < cfg.push_grace_minutes * 60:
        return Check("push", "")
    n = len(stamps)
    return Check("push", f"⚠️ {n} commit{'s' * (n > 1)} unpushed", True)


def _restic_env(cfg: Config) -> dict:
    env = dict(os.environ)
    if cfg.restic_env:
        for line in cfg.restic_env.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and not key.startswith("#"):
                env[key.strip()] = value.strip().strip("\"'")
    return env


def last_restic_snapshot(cfg: Config) -> float:
    env = _restic_env(cfg)
    out = _run([cfg.restic_bin, "snapshots", "--latest", "1", "--tag", cfg.restic_tag,
                "--json", "--no-lock"], timeout=90, env=env)
    # restic prints nanoseconds, more than fromisoformat promises to take.
    times = [datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", s["time"])).timestamp()
             for s in json.loads(out) or []]
    if not times:
        raise OSError("the repository has no snapshot")
    return max(times)


def check_restic(cfg: Config, now: float) -> Check:
    if not cfg.restic_env and not os.getenv("RESTIC_REPOSITORY"):
        return Check("restic", "restic not configured")
    age = now - last_restic_snapshot(cfg)
    bad = age > cfg.restic_max_hours * 3600
    return Check("restic", ("⚠️ " if bad else "") + f"restic {human(age)} ago", bad)


def check_index(cfg: Config, now: float) -> Check:
    con = db.connect(cfg.db, readonly=True)
    try:
        beat = db.get_meta(con, "heartbeat_indexer")
    finally:
        con.close()
    if beat is None:
        return Check("index", "⚠️ index never ran", True)
    lag = now - float(beat)
    if lag <= cfg.index_max_minutes * 60:
        return Check("index", "index live")
    return Check("index", f"⚠️ index {human(lag)} stale", True)


def check_scheduler(state: State, now: float) -> Check:
    beat = state.get("heartbeat_scheduler")
    if beat is None or now - float(beat) <= SCHEDULER_MAX_AGE:
        return Check("scheduler", "")
    return Check("scheduler", f"⚠️ scheduler {human(now - float(beat))} stale", True)


class Monitor:
    """Runs the checks, with a small cache because /healthz is polled and public."""

    def __init__(self, cfg: Config, state: State, clock: Callable[[], float] = time.time):
        self.cfg, self.state, self.clock = cfg, state, clock
        self._cache: tuple[float, list[Check]] | None = None
        self._restic: tuple[float, Check] | None = None

    def _guard(self, name: str, fn: Callable[[], Check]) -> Check:
        try:
            return fn()
        except (OSError, ValueError, KeyError, sqlite3.Error, subprocess.SubprocessError) as e:
            log.warning("Health check %s failed: %s", name, e)
            return Check(name, f"⚠️ {name} check failed", True)

    def _restic_cached(self, now: float, fresh: bool) -> Check:
        if not fresh and self._restic:
            at, check = self._restic
            if now - at < (RESTIC_TTL_BAD if check.bad else RESTIC_TTL_OK):
                return check
        check = self._guard("restic", lambda: check_restic(self.cfg, now))
        self._restic = (now, check)
        return check

    def checks(self, fresh: bool = False, cached_only: bool = False) -> list[Check]:
        """`cached_only` never waits for restic: /healthz has to answer the watchdog at once."""
        now = self.clock()
        if not fresh and self._cache and now - self._cache[0] < CACHE_SECONDS:
            return self._cache[1]
        if cached_only:
            restic = self._restic[1] if self._restic else Check("restic", "restic not checked yet")
        else:
            restic = self._restic_cached(now, fresh)
        result = [
            self._guard("snapshot", lambda: check_snapshot(self.cfg, now)),
            self._guard("push", lambda: check_push(self.cfg, now)),
            restic,
            self._guard("index", lambda: check_index(self.cfg, now)),
            self._guard("scheduler", lambda: check_scheduler(self.state, now)),
        ]
        if not cached_only:
            self._cache = (now, result)
        return result


def line(checks: list[Check]) -> str:
    mark = "🔴 " if any(c.bad for c in checks) else "✅ "
    return mark + " · ".join(c.text for c in checks if c.text)


def alert_transitions(monitor: Monitor, send: Callable[[str], object]) -> None:
    """One message when a check turns red and one when it recovers, never one per poll."""
    for check in monitor.checks():
        key, current = f"alert:{check.name}", "bad" if check.bad else "ok"
        before = monitor.state.get(key)
        if before == current:
            continue
        if check.bad:
            send(f"🔴 {check.text.removeprefix('⚠️ ')}")
        elif before == "bad":
            send(f"✅ recovered: {check.text or check.name}")
        monitor.state.set(key, current)          # only after a successful send
