"""The morning message. Silence is content: a section with nothing to say is absent."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .. import conflicts, health, notify, resurface
from ..config import Config
from ..search import db, query, todos
from ..search.embed import Embedder
from ..search.indexer import CONFLICT, parse

log = logging.getLogger(__name__)

UNPOLISHED_DAYS = 3
RETRY_SECONDS = 300.0


@dataclass
class Digest:
    text: str
    buttons: list[list[dict]] = field(default_factory=list)
    resurfaced: str | None = None       # path to mark as shown once the message is delivered


def local_now(cfg: Config) -> datetime:
    return datetime.now(ZoneInfo(cfg.timezone))


def day_bounds(day: date, zone: str) -> tuple[float, float]:
    """Unix range of a local calendar day. Correct on 23 and 25 hour days."""
    tz = ZoneInfo(zone)
    nxt = day + timedelta(days=1)
    return (datetime(day.year, day.month, day.day, tzinfo=tz).timestamp(),
            datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz).timestamp())


def activity(con, day: date, zone: str) -> tuple[int, int]:
    start, end = day_bounds(day, zone)
    row = con.execute(
        """SELECT count(*), count(CASE WHEN substr(created, 1, 10) = ? THEN 1 END)
           FROM notes WHERE mtime >= ? AND mtime < ?""", (day.isoformat(), start, end)).fetchone()
    return row[0], row[1]


def count_unpolished(cfg: Config, now: datetime) -> int:
    """Voice notes still `polish: pending` after a few days."""
    cutoff = now - timedelta(days=UNPOLISHED_DAYS)
    total = 0
    for path in (cfg.vault / cfg.inbox_dir).rglob("*.md"):
        if CONFLICT in path.name or any(p.startswith(".") for p in path.relative_to(cfg.vault).parts):
            continue
        meta, _ = parse(path.read_text(encoding="utf-8", errors="replace"))
        if str(meta.get("polish", "")).lower() != "pending":
            continue
        try:
            captured = datetime.fromisoformat(str(meta.get("captured") or meta.get("created")))
        except ValueError:
            captured = datetime.fromtimestamp(path.stat().st_mtime)
        if captured.tzinfo is None:
            captured = captured.replace(tzinfo=now.tzinfo)
        total += captured < cutoff
    return total


def _plural(n: int) -> str:
    return "" if n == 1 else "s"


def build(cfg: Config, monitor: health.Monitor, embedder: Embedder | None = None,
          now: datetime | None = None) -> Digest:
    """Render whatever works: one broken query yields a partial digest, never a missing one."""
    now = now or local_now(cfg)
    today = now.date()
    parts = [f"🧠 {now:%a %d %b}", ""]
    buttons: list[list[dict]] = []
    shown: str | None = None
    failed = False
    con = None

    def inbox():
        count, _ = query.inbox(con, cfg.inbox_dir, cfg.inbox_tag, limit=0)
        return f"📥 Inbox: {count} — /inbox" if count else None

    def unpolished():
        n = count_unpolished(cfg, now)
        return f"🎙️ {n} voice note{_plural(n)} unpolished — /inbox" if n else None

    def yesterday():
        touched, created = activity(con, today - timedelta(days=1), cfg.timezone)
        if not touched:
            return None
        new = f", {created} new" if created else ""
        return f"✍️ Yesterday: {touched} note{_plural(touched)} touched{new} — /yesterday"

    def sync_conflicts():
        n = conflicts.count(cfg.vault)
        return f"⚠️ {n} sync conflict{_plural(n)} — /conflicts" if n else None

    def tasks():
        c = todos.counts(con, today)
        if not c["open"]:
            return None
        over = f" ({c['overdue']} overdue)" if c["overdue"] else ""
        return f"☑️ {c['open']} open todo{_plural(c['open'])}{over} — /todo"

    def resurfaced():
        nonlocal shown
        skip = (cfg.daily_dir, cfg.inbox_dir, cfg.archive_dir)
        path = resurface.pick(con, monitor.state, today, now.timestamp(), skip)
        if path is None:
            return None
        card = resurface.card(con, path, embedder, skip)
        folder = Path(path).parent.as_posix()
        lines = ["", "🔄 Resurfaced", card["title"] + (f" — {folder}" if folder != "." else "")]
        if card["snippet"]:
            lines.append(f"“{card['snippet']}”")
        if card["neighbour"]:
            lines.append(f"↔ never linked: {card['neighbour']}")
        buttons.append([{"text": label, "data": f"r:{action}:{card['id']}"}
                        for label, action in (("Open", "o"), ("Snooze", "s"), ("Archive", "a"))])
        shown = path
        return "\n".join(lines)

    try:
        for section in (inbox, unpolished, yesterday, sync_conflicts, tasks, resurfaced):
            try:
                con = con or db.connect(cfg.db, readonly=True)
                text = section()
            except Exception:
                log.exception("Digest section %s failed", section.__name__)
                failed = True
                continue
            if text is not None:
                parts.append(text)
    finally:
        if con:
            con.close()

    try:
        footer = health.line(monitor.checks())
    except Exception:
        log.exception("Digest health footer failed")
        footer, failed = "🔴 health checks failed", True
    if parts[-1] != "":
        parts.append("")
    parts.append(footer)
    if failed:
        parts.append("⚠️ digest partial")
    return Digest("\n".join(parts), buttons, shown)


def mark_delivered(monitor: health.Monitor, digest: Digest) -> None:
    if digest.resurfaced:
        monitor.state.mark_shown(digest.resurfaced, time.time())


def send_if_due(cfg: Config, monitor: health.Monitor, embedder: Embedder | None = None,
                now: datetime | None = None, send=notify.send) -> bool:
    """Called every minute. Sends once per local day, at or after the digest time.

    Comparing against the local wall clock makes DST a non-issue, and a Pi that was off at
    08:00 sends as soon as it is back.
    """
    now = now or local_now(cfg)
    today = now.date().isoformat()
    state = monitor.state
    if now.strftime("%H:%M") < cfg.digest_time or state.get("digest_sent") == today:
        return False
    if now.timestamp() - float(state.get("digest_attempt") or 0) < RETRY_SECONDS:
        return False
    state.set("digest_attempt", str(now.timestamp()))
    try:
        digest = build(cfg, monitor, embedder, now)
    except Exception:
        log.exception("Building the digest failed")
        digest = Digest("⚠️ The digest failed to build. Check journalctl -u brain-core.")
    send(cfg, digest.text, digest.buttons)       # raises: retried after RETRY_SECONDS
    state.set("digest_sent", today)
    mark_delivered(monitor, digest)
    return True
