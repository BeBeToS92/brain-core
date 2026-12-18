"""Send-only Telegram. Taps and commands are received by the bot, never by the core."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import Config

MAX_MESSAGE = 4000


class NotifyError(RuntimeError):
    pass


def configured(cfg: Config) -> bool:
    return bool(cfg.telegram_token and cfg.telegram_chat_id)


def send(cfg: Config, text: str, buttons: list[list[dict]] | None = None) -> None:
    """`buttons`: rows of {"text", "data"}."""
    if not configured(cfg):
        raise NotifyError("TELEGRAM_BOT_TOKEN and BRAIN_TELEGRAM_CHAT_ID are not set")
    payload: dict = {"chat_id": cfg.telegram_chat_id, "text": text[:MAX_MESSAGE],
                     "disable_web_page_preview": True}
    if buttons:
        payload["reply_markup"] = {"inline_keyboard": [
            [{"text": b["text"], "callback_data": b["data"]} for b in row] for row in buttons]}
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{cfg.telegram_token}/sendMessage",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            response.read()
    except (urllib.error.URLError, OSError) as e:
        # Never include the URL: it carries the bot token.
        reason = getattr(e, "code", None) or type(e).__name__
        raise NotifyError(f"sendMessage failed: {reason}") from None
