"""The embedding backend: MiniLM-class models on ONNX Runtime (no PyTorch).

fastembed is imported lazily, so tests and keyword-only commands never pay for it.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PROSE = re.compile(r"[A-Za-zÀ-ÿ]{3,}")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_docs(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def embed_text(title: str, heading: str | None, body: str) -> str:
    """What gets embedded is not what gets displayed: the breadcrumb gives a chunk its context."""
    crumb = f"{title} › {heading}" if heading else title
    return f"{crumb}\n\n{body}"


def worth_embedding(text: str) -> bool:
    """Skip table rules, bare link lists and stubs: their vectors all look alike and crowd out
    real results. They stay in FTS5, where an exact hit is still useful."""
    words = PROSE.findall(text)
    return len(words) >= 12 and len(" ".join(words)) > 0.4 * len(text)


class FastEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: Path | None = None, threads: int = 3):
        self.name = model
        self.cache_dir = cache_dir
        self.threads = threads                    # leave a core for Whisper on a 4-core Pi
        self._model = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        """From fastembed's catalogue, so asking does not load the model."""
        if self._dim is None:
            from fastembed import TextEmbedding

            for entry in TextEmbedding.list_supported_models():
                if entry["model"].lower() == self.name.lower():
                    self._dim = int(entry["dim"])
                    break
            else:
                raise SystemExit(f"Unknown embedding model: {self.name}")
        return self._dim

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.name, threads=self.threads,
                    cache_dir=str(self.cache_dir) if self.cache_dir else None)
            return self._model

    def embed_docs(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._load().embed(texts, batch_size=16)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._load().query_embed([text]))).tolist()
