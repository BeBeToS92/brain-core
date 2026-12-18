"""Environment -> frozen Config. Fails fast on bad values."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

BACKENDS = frozenset({"hailo", "ollama", "cpu", "cloud", "fake"})


def _backend(name: str, default: str) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in BACKENDS:
        raise SystemExit(f"{name}={value!r} is not one of {sorted(BACKENDS)}")
    return value


@dataclass(frozen=True)
class Config:
    vault: Path
    db: Path
    llm_enrich: str
    llm_ask: str
    api_host: str
    api_port: int
    # Hailo GenAI: path to the pre-compiled LLM .hef (see Phase 5 §5.1 for how to pick one).
    # Every published Hailo LLM has a 2048-token context shared by prompt AND output.
    hailo_hef: Path | None = None
    hailo_max_tokens: int = 1024
    # Ollama-compatible server: desktop Ollama, or hailo-ollama on the Pi.
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    # Phase 5 /ask. The context is shared by prompt and answer; published Hailo LLMs have 2048.
    context_tokens: int = 2048
    ask_chunks: int = 4
    ask_max_tokens: int = 400
    # Phase 3: search + web. Secrets are required by `brain serve`, not by every CLI command.
    password_hash: str = ""
    secret_key: str = ""
    api_token: str = ""
    vault_name: str = "SecondBrain"
    # Vault-relative folders never indexed. Hidden dirs and *.sync-conflict-* are always skipped.
    exclude: tuple[str, ...] = ("Templates",)
    rescan_seconds: int = 3600                  # backstop scan; the watcher does the real work
    daily_dir: str = "Daily"
    daily_format: str = "%Y-%m-%d"
    inbox_dir: str = "00-Inbox"
    inbox_tag: str = "inbox"
    cookie_secure: bool = True
    session_days: int = 30
    login_attempts_per_minute: int = 5
    # Phase 4: embeddings. An empty model name means keyword search only.
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_threads: int = 3
    model_cache: Path | None = None
    # Phase 6: digest, health checks, resurfacing.
    state_db: Path | None = None                # default: state.db next to brain.db
    timezone: str = "Europe/Rome"
    digest_time: str = "08:00"
    archive_dir: str = "04-Archive"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    git_upstream: str = ""                      # "" = origin/<current branch>
    restic_env: Path | None = None
    restic_bin: str = "restic"
    restic_tag: str = "brain"
    snapshot_max_hours: float = 6
    push_grace_minutes: float = 30
    restic_max_hours: float = 36
    index_max_minutes: float = 60

    @property
    def state_path(self) -> Path:
        return self.state_db or self.db.parent / "state.db"

    def require_web_secrets(self) -> None:
        missing = [n for n, v in (("BRAIN_PASSWORD_HASH", self.password_hash),
                                  ("BRAIN_SECRET_KEY", self.secret_key),
                                  ("BRAIN_API_TOKEN", self.api_token)) if not v]
        if missing:
            raise SystemExit(f"{', '.join(missing)} not set")
        if not self.vault.is_dir():
            raise SystemExit(f"BRAIN_VAULT does not exist or is not a directory: {self.vault}")
        if self.db.resolve().is_relative_to(self.vault.resolve()):
            # The index is derived state; inside the vault it would be synced and committed.
            raise SystemExit(f"BRAIN_DB must live outside the vault: {self.db}")
        if self.state_path.resolve().is_relative_to(self.vault.resolve()):
            raise SystemExit(f"BRAIN_STATE_DB must live outside the vault: {self.state_path}")

    @property
    def inbox(self) -> Path:
        return self.vault / "00-Inbox"


def _bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _list(value: str) -> tuple[str, ...]:
    return tuple(x.strip().strip("/") for x in value.split(",") if x.strip().strip("/"))


def _int(name: str, default: str) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError as e:
        raise SystemExit(f"{name} must be an integer") from e


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError as e:
        raise SystemExit(f"{name} must be a number") from e


def _digest_time(value: str) -> str:
    try:
        return datetime.strptime(value.strip(), "%H:%M").strftime("%H:%M")
    except ValueError as e:
        raise SystemExit(f"BRAIN_DIGEST_TIME={value!r} is not HH:MM") from e


def _timezone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError) as e:
        raise SystemExit(f"BRAIN_TIMEZONE={value!r} is not a known time zone") from e
    return value


def load_config() -> Config:
    from dotenv import load_dotenv

    load_dotenv()
    db_path = Path(os.getenv("BRAIN_DB", "/srv/brain/brain.db"))
    model = os.getenv("BRAIN_EMBED_MODEL", Config.embed_model).strip()
    cache = os.getenv("BRAIN_MODEL_CACHE", "").strip()
    hef = os.getenv("BRAIN_HAILO_HEF", "").strip()
    state = os.getenv("BRAIN_STATE_DB", "").strip()
    restic_env = os.getenv("BRAIN_RESTIC_ENV", "").strip()
    chat = (os.getenv("BRAIN_TELEGRAM_CHAT_ID", "").strip()
            or os.getenv("ALLOWED_USER_IDS", "").split(",")[0].strip())
    return Config(
        vault=Path(os.getenv("BRAIN_VAULT", "/srv/brain/vault")),
        db=db_path,
        llm_enrich=_backend("BRAIN_LLM_ENRICH", "cpu"),
        llm_ask=_backend("BRAIN_LLM_ASK", "ollama"),
        api_host=os.getenv("BRAIN_API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("BRAIN_API_PORT", "8080")),
        hailo_hef=Path(hef).expanduser() if hef else None,
        hailo_max_tokens=int(os.getenv("BRAIN_HAILO_MAX_TOKENS", "1024")),
        ollama_url=os.getenv("BRAIN_OLLAMA_URL", Config.ollama_url).strip(),
        ollama_model=os.getenv("BRAIN_OLLAMA_MODEL", Config.ollama_model).strip(),
        context_tokens=max(_int("BRAIN_CONTEXT_TOKENS", "2048"), 512),
        ask_chunks=max(_int("BRAIN_ASK_CHUNKS", "4"), 1),
        ask_max_tokens=max(_int("BRAIN_ASK_MAX_TOKENS", "400"), 32),
        password_hash=os.getenv("BRAIN_PASSWORD_HASH", "").strip(),
        secret_key=os.getenv("BRAIN_SECRET_KEY", "").strip(),
        api_token=os.getenv("BRAIN_API_TOKEN", "").strip(),
        vault_name=os.getenv("BRAIN_VAULT_NAME", "SecondBrain"),
        exclude=_list(os.getenv("BRAIN_EXCLUDE", "Templates")),
        rescan_seconds=max(_int("BRAIN_RESCAN_SECONDS", "3600"), 10),
        daily_dir=os.getenv("BRAIN_DAILY_DIR", "Daily").strip("/"),
        daily_format=os.getenv("BRAIN_DAILY_FORMAT", "%Y-%m-%d"),
        inbox_dir=os.getenv("BRAIN_INBOX_DIR", "00-Inbox").strip("/"),
        inbox_tag=os.getenv("BRAIN_INBOX_TAG", "inbox"),
        cookie_secure=_bool(os.getenv("BRAIN_COOKIE_SECURE", "true")),
        embed_model="" if model.lower() in {"off", "none"} else model,
        embed_threads=max(_int("BRAIN_EMBED_THREADS", "3"), 1),
        # Not fastembed's default (/tmp): a private /tmp would re-download on every restart.
        model_cache=Path(cache).expanduser() if cache else db_path.parent / "models",
        state_db=Path(state).expanduser() if state else None,
        timezone=_timezone(os.getenv("BRAIN_TIMEZONE", Config.timezone).strip()),
        digest_time=_digest_time(os.getenv("BRAIN_DIGEST_TIME", Config.digest_time)),
        archive_dir=os.getenv("BRAIN_ARCHIVE_DIR", Config.archive_dir).strip("/"),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=chat,
        git_upstream=os.getenv("BRAIN_GIT_UPSTREAM", Config.git_upstream).strip(),
        restic_env=Path(restic_env).expanduser() if restic_env else None,
        restic_bin=os.getenv("BRAIN_RESTIC_BIN", Config.restic_bin).strip(),
        restic_tag=os.getenv("BRAIN_RESTIC_TAG", Config.restic_tag).strip(),
        snapshot_max_hours=_number("BRAIN_SNAPSHOT_MAX_HOURS", Config.snapshot_max_hours),
        push_grace_minutes=_number("BRAIN_PUSH_GRACE_MINUTES", Config.push_grace_minutes),
        restic_max_hours=_number("BRAIN_RESTIC_MAX_HOURS", Config.restic_max_hours),
        index_max_minutes=_number("BRAIN_INDEX_MAX_MINUTES", Config.index_max_minutes),
    )
