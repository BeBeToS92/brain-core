"""Ollama HTTP backend: desktop Ollama today, `hailo-ollama` on the Pi (Route A).

Standard library only. The server owns the model and keeps it loaded; this is just a client.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Iterator

from .base import LLMUnavailable

# Reasoning models (Qwen3, DeepSeek-R1) may wrap their scratchpad in the answer.
_THINK = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)


class OllamaLLM:
    def __init__(self, url: str, model: str, *, context_tokens: int = 2048, timeout: float = 120.0, seed: int = 42):
        if not model:
            raise LLMUnavailable("BRAIN_OLLAMA_MODEL is not set")
        self.url = url.rstrip("/")
        self.model = model
        self.context_tokens = context_tokens
        self.timeout = timeout
        self.seed = seed

    def _chunks(self, prompt: str, system: str | None, max_tokens: int, temperature: float,
                stream: bool) -> Iterator[str]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            # hailo-ollama unloads an idle model after ~5 min and reloading costs ~12 s: keep it resident.
            "keep_alive": -1,
            # num_ctx matches the prompt budget, so the server never truncates on its own.
            "options": {"temperature": temperature, "num_predict": max_tokens,
                        "num_ctx": self.context_tokens, "seed": self.seed},
        }
        request = urllib.request.Request(
            self.url + "/api/chat", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for line in response:                      # one JSON object per line
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMUnavailable(f"Ollama: {data['error']}")
                    if piece := (data.get("message") or {}).get("content"):
                        yield piece
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise LLMUnavailable(f"Ollama returned {e.code}: {detail}") from e
        except (OSError, ValueError) as e:                 # refused, timed out, not JSON
            raise LLMUnavailable(f"Ollama at {self.url} is not usable: {e}") from e

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
                 temperature: float = 0.2, **_) -> str:
        text = "".join(self._chunks(prompt, system, max_tokens, temperature, stream=False))
        return _THINK.sub("", text).strip()

    def stream(self, prompt: str, *, system: str | None = None, max_tokens: int = 512,
               temperature: float = 0.2, **_) -> Iterator[str]:
        yield from self._chunks(prompt, system, max_tokens, temperature, stream=True)
