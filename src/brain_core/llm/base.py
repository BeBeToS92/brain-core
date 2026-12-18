"""The LLM protocol, the shared device lock, and a deterministic fake for tests."""
from __future__ import annotations

import threading
from typing import Iterator, Protocol


class DeviceBusy(Exception):
    """A batch caller asked for the accelerator while someone else held it. Skip and retry later."""


class LLMUnavailable(Exception):
    """The backend is not installed, not running, or refused the request."""


class LLM(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        interactive: bool = False,
    ) -> str: ...

    def stream(self, prompt: str, **kw) -> Iterator[str]: ...


class FakeLLM:
    """Deterministic backend for tests and dry runs. Echoes the prompt unless given a reply."""

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[dict] = []

    def generate(self, prompt: str, *, system: str | None = None, **kw) -> str:
        self.calls.append({"prompt": prompt, "system": system, **kw})
        return self.reply if self.reply is not None else prompt

    def stream(self, prompt: str, **kw) -> Iterator[str]:
        yield self.generate(prompt, **kw)


class GuardedLLM:
    """Serialises every call to one underlying model behind one lock.

    Interactive callers (`/ask`, voice) wait for the lock. Batch callers (enrich)
    do not: they get DeviceBusy and try again on their next tick.
    """

    def __init__(self, inner, lock: threading.Lock | None = None):
        self._inner = inner
        self._lock = lock or threading.Lock()

    def generate(self, prompt: str, *, interactive: bool = False, **kw) -> str:
        if not self._lock.acquire(blocking=interactive):
            raise DeviceBusy
        try:
            return self._inner.generate(prompt, **kw)
        finally:
            self._lock.release()

    def stream(self, prompt: str, *, interactive: bool = False, **kw) -> Iterator[str]:
        if not self._lock.acquire(blocking=interactive):
            raise DeviceBusy
        try:
            yield from self._inner.stream(prompt, **kw)
        finally:
            self._lock.release()

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close:
            close()
