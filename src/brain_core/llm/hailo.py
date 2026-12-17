"""Hailo-10H GenAI backend.

The model is a pre-compiled .hef resident on the module. It is opened ONCE (first use or at
startup) and kept for the life of the process: reloading weights costs seconds.

Written against the `hailo_platform.genai` Python API (HailoRT with GenAI support):

    vdevice = VDevice(VDevice.create_params())
    llm     = LLM(vdevice, "/path/model.hef")
    text    = llm.generate_all(prompt=[{"role": ..., "content": [{"type": "text", "text": ...}]}], ...)
    llm.clear_context()

That stack is newer than the vision Model Zoo and its docs are thin, so every call is
signature-checked and `brain llm probe` exists to verify it on the real board (Phase 5 §5.1).
Nothing here is imported until the backend is actually used, so the rest of brain-core
installs and tests on a machine with no Hailo runtime.
"""
from __future__ import annotations

import inspect
import re
import time
from pathlib import Path
from typing import Iterator

# Chat-template control tokens some builds leak into the text.
_SPECIAL = re.compile(r"<\|[^|>]{1,32}\|>|</?s>")


def _message(role: str, text: str) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def build_messages(prompt: str, system: str | None) -> list[dict]:
    msgs = [_message("system", system)] if system else []
    msgs.append(_message("user", prompt))
    return msgs


def strip_special(text: str) -> str:
    return _SPECIAL.sub("", text)


def clean_output(text: str) -> str:
    return strip_special(text).strip()


def _accepted(fn, kwargs: dict) -> dict:
    """Keep only keyword arguments the installed HailoRT version actually accepts."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


class HailoLLM:
    def __init__(self, hef_path: Path | str | None, *, seed: int = 42):
        if not hef_path:
            raise SystemExit("BRAIN_HAILO_HEF is not set: point it at the LLM .hef (Phase 5 §5.1)")
        self.hef_path = Path(hef_path)
        self.seed = seed
        self._vdevice = None
        self._llm = None

    # -- lifecycle -----------------------------------------------------------------
    def open(self) -> None:
        if self._llm is not None:
            return
        if not self.hef_path.exists():
            raise SystemExit(f"Hailo LLM .hef not found: {self.hef_path}")
        try:
            from hailo_platform import VDevice
            from hailo_platform.genai import LLM
        except ImportError as e:
            raise SystemExit(
                "hailo_platform with GenAI support is not installed. "
                "Install the HailoRT Python wheel for the 10H, or use BRAIN_LLM_ENRICH=cpu."
            ) from e
        self._vdevice = VDevice(VDevice.create_params())
        self._llm = LLM(self._vdevice, str(self.hef_path))

    def close(self) -> None:
        for obj in (self._llm, self._vdevice):
            release = getattr(obj, "release", None)
            if release:
                release()
        self._llm = self._vdevice = None

    # -- generation ----------------------------------------------------------------
    def _kwargs(self, fn, max_tokens: int, temperature: float) -> dict:
        return _accepted(fn, {"temperature": temperature, "seed": self.seed, "max_generated_tokens": max_tokens})

    def generate(
        self, prompt: str, *, system: str | None = None, max_tokens: int = 512, temperature: float = 0.2, **_
    ) -> str:
        self.open()
        messages = build_messages(prompt, system)
        try:
            kw = self._kwargs(self._llm.generate_all, max_tokens, temperature)
            return clean_output(self._llm.generate_all(prompt=messages, **kw))
        finally:
            # Each call is independent: never let one note's context leak into the next.
            self._llm.clear_context()

    def stream(
        self, prompt: str, *, system: str | None = None, max_tokens: int = 512, temperature: float = 0.2, **_
    ) -> Iterator[str]:
        self.open()
        messages = build_messages(prompt, system)
        try:
            kw = self._kwargs(self._llm.generate, max_tokens, temperature)
            with self._llm.generate(prompt=messages, **kw) as gen:
                for token in gen:
                    # Tokens carry their own leading spaces: strip control tokens only, never whitespace.
                    if (piece := strip_special(token)):
                        yield piece
        finally:
            self._llm.clear_context()


def probe(llm, *, prompt: str = "Rewrite with correct punctuation: ciao come stai oggi io sto bene", runs: int = 5) -> dict:
    """Measure what Phase 5 §5.1 asks for: time to first token, not just steady-state tok/s."""
    ttfts, rates = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        first = None
        n = 0
        for _piece in llm.stream(prompt, max_tokens=64):
            n += 1
            if first is None:
                first = time.perf_counter() - t0
        total = time.perf_counter() - t0
        ttfts.append(first if first is not None else total)
        if first is not None and total > first and n > 1:
            rates.append((n - 1) / (total - first))
    ttfts.sort()
    return {
        "runs": runs,
        "ttft_median_s": round(ttfts[len(ttfts) // 2], 3),
        "ttft_worst_s": round(ttfts[-1], 3),
        "pieces_per_s": round(sum(rates) / len(rates), 2) if rates else None,
    }
