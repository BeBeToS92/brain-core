"""Environment -> frozen Config. Fails fast on bad values."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKENDS = frozenset({"hailo", "cpu", "cloud", "fake"})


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

    @property
    def inbox(self) -> Path:
        return self.vault / "00-Inbox"


def load_config() -> Config:
    from dotenv import load_dotenv

    load_dotenv()
    hef = os.getenv("BRAIN_HAILO_HEF", "").strip()
    return Config(
        vault=Path(os.getenv("BRAIN_VAULT", "/srv/brain/vault")),
        db=Path(os.getenv("BRAIN_DB", "/srv/brain/brain.db")),
        llm_enrich=_backend("BRAIN_LLM_ENRICH", "cpu"),
        llm_ask=_backend("BRAIN_LLM_ASK", "cpu"),
        api_host=os.getenv("BRAIN_API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("BRAIN_API_PORT", "8080")),
        hailo_hef=Path(hef).expanduser() if hef else None,
        hailo_max_tokens=int(os.getenv("BRAIN_HAILO_MAX_TOKENS", "1024")),
    )
