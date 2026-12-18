"""`/ask`: retrieve a few passages, let the model answer from them only, check its citations."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field

from .search import query as search
from .search.embed import Embedder

NOT_FOUND = "Not in the vault."
MAX_QUESTION = 500
PER_NOTE = 2                    # passages from one note, so a long note can't fill the context
CHARS_PER_TOKEN = 3             # no tokenizer here: deliberately pessimistic for English and Italian
MARGIN_TOKENS = 64              # chat template

SYSTEM = f"""Answer the question using ONLY the excerpts you are given.
Cite every claim with the bracketed number of its source, like [2].
If the excerpts do not contain the answer, say exactly: "{NOT_FOUND}" Do not use outside knowledge.
Answer in the language of the question. Be brief."""

PROMPT = """EXCERPTS
{context}

QUESTION: {question}
ANSWER:"""

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Source:
    n: int
    path: str
    title: str
    heading: str | None


@dataclass(frozen=True)
class Answer:
    answer: str
    found: bool
    sources: list[Source] = field(default_factory=list)     # only the ones the answer cites
    invalid: list[int] = field(default_factory=list)        # cited numbers that don't exist
    uncited: bool = False                                   # claims with no citation at all

    def as_dict(self) -> dict:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def retrieve(con: sqlite3.Connection, question: str, embedder: Embedder | None, limit: int) -> list[dict]:
    """Best passages (not notes), keyword and vector rankings fused."""
    kw = search.keyword_search(con, question, search.DEPTH, any_term=True)
    vec = search.vector_search(con, question, embedder)
    fused = search.rrf([h[0] for h in kw], [h[0] for h in vec])
    out: list[dict] = []
    per_note: dict[str, int] = {}
    for cid in sorted(fused, key=lambda c: (-fused[c], c)):
        row = con.execute(
            """SELECT c.note_path AS path, n.title, c.heading, c.text
               FROM chunks c JOIN notes n ON n.path = c.note_path WHERE c.id = ?""", (cid,)).fetchone()
        if row is None or per_note.get(row["path"], 0) >= PER_NOTE:
            continue
        per_note[row["path"]] = per_note.get(row["path"], 0) + 1
        out.append(dict(row))
        if len(out) == limit:
            break
    return out


def _block(n: int, hit: dict) -> str:
    where = f"{hit['title']} › {hit['heading']}" if hit["heading"] else hit["title"]
    return f"[{n}] ({where})\n{hit['text']}"


def fit(hits: list[dict], budget: int) -> tuple[list[dict], str]:
    """Keep the best-ranked passages that fit in `budget` tokens; drop from the bottom."""
    kept: list[dict] = []
    blocks: list[str] = []
    for hit in hits:
        block = _block(len(kept) + 1, hit)
        if estimate_tokens("\n\n".join(blocks + [block])) > budget:
            if not kept:                                    # even the best one is too long: cut it
                kept.append(hit)
                blocks.append(block[: budget * CHARS_PER_TOKEN])
            break
        kept.append(hit)
        blocks.append(block)
    return kept, "\n\n".join(blocks)


def _check(text: str, hits: list[dict]) -> Answer:
    if not text or NOT_FOUND.rstrip(".").lower() in text.lower():
        return Answer(NOT_FOUND, found=False)
    cited = sorted({int(n) for group in CITATION.findall(text) for n in group.split(",")})
    sources = [Source(n, hits[n - 1]["path"], hits[n - 1]["title"], hits[n - 1]["heading"])
               for n in cited if 1 <= n <= len(hits)]
    return Answer(text, found=True, sources=sources,
                  invalid=[n for n in cited if not 1 <= n <= len(hits)], uncited=not cited)


def ask(con: sqlite3.Connection, llm, question: str, embedder: Embedder | None, *,
        chunks: int = 4, context_tokens: int = 2048, max_tokens: int = 400) -> Answer:
    question = " ".join(question.split())[:MAX_QUESTION]
    hits = retrieve(con, question, embedder, chunks) if question else []
    if not hits:
        return Answer(NOT_FOUND, found=False)               # nothing to read: don't ask the model
    overhead = estimate_tokens(SYSTEM + PROMPT.format(context="", question=question))
    budget = max(context_tokens - max_tokens - overhead - MARGIN_TOKENS, 100)
    hits, context = fit(hits, budget)
    text = llm.generate(PROMPT.format(context=context, question=question), system=SYSTEM,
                        max_tokens=max_tokens, temperature=0.1, interactive=True)
    return _check(text.strip(), hits)
