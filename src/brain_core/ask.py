"""`/ask`: retrieve a few passages, let the model answer from them only, check its citations."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field, replace

from .search import query as search
from .search.embed import Embedder

NOT_FOUND = "Not in the vault."
MAX_QUESTION = 500
PER_NOTE = 2                    # passages from one note, so a long note can't fill the context
CHARS_PER_TOKEN = 3             # no tokenizer here: deliberately pessimistic for English and Italian
MARGIN_TOKENS = 64              # chat template

SYSTEM = f"""Answer the question using ONLY the excerpts you are given.
Write one to three short sentences. End EVERY sentence with the bracketed number of the excerpt it comes from, like [2].
Copy the wording of the excerpts where you can. Never add facts that are not in them.
Only if none of the excerpts mention the topic of the question, say exactly: "{NOT_FOUND}"
Answer in the language of the question.

Example
EXCERPTS
[1] (Tea > Brewing)
Green tea is brewed at 80 degrees for two minutes.

QUESTION: How do I brew green tea?
ANSWER: Brew it at 80 degrees for two minutes [1]."""

PROMPT = """EXCERPTS
{context}

QUESTION: {question}
ANSWER (every sentence ends with a [number]):"""

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
WORD = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    "this that with from have been were will would could should there their about which when what "
    "into than then them they these those also only does done your ours "
    "della delle degli dello nella nelle sono come anche questo questa questi quello perché cosa "
    "alla alle agli dalla dalle dell nell sulla sulle essere stato stata fatto fare "
    "much many long each every quanto quanti quanta quante quale quali dove quando avere possono pu\u00f2".split())
REFUSAL = re.compile(r"\b(i am sorry|i'm sorry|i can(?:'|no)t (?:assist|help|answer)|as an ai|mi dispiace|non posso (?:aiutare|rispondere))", re.I)
NAMED_PER_NOTE = 3              # passages from a note the question names
MIN_NAMED_CONTEXT = 3           # below this many passages from named notes, other notes fill the rest
MAX_NAMED = 2                  # notes named in the question whose opening passage is always included
NOT_FOUND_ANYWHERE = re.compile(r"\b(not|non)\s+(in|nel|è nel|e' nel)\s+(the\s+)?vault|non (è|e') (presente )?nel vault", re.I)
GROUNDED = 0.5                 # share of a sentence's content words that must appear in one excerpt
MIN_TERMS = 3                   # shorter sentences ("Yes.") are not judged
NUMBER_WORDS = frozenset(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "twenty thirty forty fifty hundred thousand million "
    "uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici "
    "sedici venti trenta quaranta cinquanta cento mille milione".split())
MISCITED = 0.2                  # how much better another excerpt must support a sentence to replace its citation
NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-ZÀ-Ý][a-zà-ÿ]{3,}\b")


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
    extractive: bool = False                                # passages quoted verbatim, not written by the model

    def as_dict(self) -> dict:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def retrieve(con: sqlite3.Connection, question: str, embedder: Embedder | None, limit: int) -> list[dict]:
    """Best passages (not notes), keyword and vector rankings fused."""
    kw = search.keyword_search(con, question, search.DEPTH, any_term=True)
    vec = search.vector_search(con, question, embedder)
    fused = search.rrf([h[0] for h in kw], [h[0] for h in vec])
    out: list[dict] = _named_leads(con, question)[:limit]
    named = {h["path"] for h in out}
    seen = {h["id"] for h in out}
    per_note: dict[str, int] = {}
    for h in out:
        per_note[h["path"]] = per_note.get(h["path"], 0) + 1
    ranked = [con.execute(
        """SELECT c.id, c.note_path AS path, n.title, c.heading, c.text
           FROM chunks c JOIN notes n ON n.path = c.note_path WHERE c.id = ?""", (cid,)).fetchone()
        for cid in sorted(fused, key=lambda c: (-fused[c], c))]
    # When the question names a note, read that note: passages from other notes only add things to confuse
    # a small model with (a Ticket to Ride designer in an answer about Pandemic). Others fill in only if short.
    for only_named in ((True, False) if named else (False,)):
        for row in ranked:
            if len(out) >= limit or (named and not only_named and len(out) >= MIN_NAMED_CONTEXT):
                break
            if row is None or row["id"] in seen or (only_named and row["path"] not in named):
                continue
            if per_note.get(row["path"], 0) >= (NAMED_PER_NOTE if row["path"] in named else PER_NOTE):
                continue
            per_note[row["path"]] = per_note.get(row["path"], 0) + 1
            seen.add(row["id"])
            out.append(dict(row))
    return out


def _named_leads(con: sqlite3.Connection, question: str) -> list[dict]:
    """The opening passage of every note the question names.

    A fact box ("Durata: 60 min", "Anno: 2022") is a poor semantic match for "how long does it last",
    but when the question names the note, the box is exactly what to read.
    """
    q = " ".join(question.split())
    named: list[tuple[int, str]] = []
    for path, title in con.execute("SELECT path, title FROM notes"):
        full = title.strip()
        for name in {full, re.split(r"\s*[:—–]\s+|\s+-\s+", full)[0]}:
            # One common word ("Ranking") must be written the way the title is; several words are specific enough.
            flags = re.I if " " in name else 0
            if len(name) >= 4 and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", q, flags):
                named.append((len(name), path))
                break
    leads: list[dict] = []
    for _, path in sorted(named, reverse=True)[:MAX_NAMED]:
        row = con.execute(
            """SELECT c.id, c.note_path AS path, n.title, c.heading, c.text
               FROM chunks c JOIN notes n ON n.path = c.note_path
               WHERE c.note_path = ? ORDER BY c.ord LIMIT 1""", (path,)).fetchone()
        if row is not None:
            leads.append(dict(row))
    return leads


def unknown_names(question: str, hits: list[dict]) -> list[str]:
    """Proper nouns in the question that no retrieved passage mentions ("Catan", "Carcassonne").

    Retrieval always returns the nearest passages, however unrelated, and a small model will happily
    answer about the missing name from them. If the thing asked about is nowhere in the excerpts, say so.
    """
    text = " ".join(f"{h['title']} {h['heading'] or ''} {h['text']}" for h in hits).lower()
    return [n for n in NAME.findall(question) if n.lower()[:5] not in text]


def plain(text: str) -> str:
    """Markdown flattened to "Key: value" lines. A small model reads a fact box far better this way."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*>\s?(\[![a-z]+\][+-]?\s*)?", "", line)         # quote and callout markers
        line = line.replace("**", "").replace("__", "").replace("`", "")
        if re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", line) and "-" in line:
            continue                                                       # table separator row
        if line.lstrip().startswith("|"):
            line = "; ".join(c.strip() for c in line.strip().strip("|").split("|") if c.strip())
        lines.extend(p.strip() for p in line.split(" · ") if p.strip())
    return "\n".join(lines)


def _block(n: int, hit: dict) -> str:
    where = f"{hit['title']} › {hit['heading']}" if hit["heading"] else hit["title"]
    return f"[{n}] ({where})\n{plain(hit['text'])}"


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


def _terms(text: str) -> set[str]:
    """Content words, cut to 5 letters so plurals and verb forms still match."""
    return {w[:5] for w in WORD.findall(text.lower()) if len(w) >= 4 and w not in STOPWORDS}


def ground(text: str, hits: list[dict]) -> str:
    """Check each sentence against the excerpts, in code, not by asking the model.

    A sentence whose content words are not mostly found in one excerpt is dropped. A supported sentence
    with no citation gets the number of the excerpt that supports it. Returns "" if nothing survives.
    """
    all_text = " ".join(f"{h['title']} {h['heading'] or ''} {h['text']}" for h in hits)
    passages = [_terms(f"{h['title']} {h['heading'] or ''} {h['text']}") for h in hits]
    kept: list[str] = []
    judged = False
    for sentence in (s.strip() for s in SENTENCE.split(text)):
        if not sentence:
            continue
        terms = _terms(CITATION.sub("", sentence))
        if len(terms) < MIN_TERMS:
            # Too short to score, but a cited sentence must still share a word with what it cites
            # ("I can't assist with that [4]" shares none).
            ref = CITATION.search(sentence)
            n = int(ref.group(1).split(",")[0]) if ref else 0
            if terms and 1 <= n <= len(passages) and not terms & passages[n - 1]:
                continue
            kept.append(sentence)
            continue
        judged = True
        scores = [len(terms & p) / len(terms) for p in passages]
        best = max(range(1, len(scores) + 1), key=lambda n: (scores[n - 1], -n), default=0)
        if not scores or scores[best - 1] < GROUNDED:
            continue
        # A figure the excerpts never state is an invention, however well the other words match.
        figures = set(re.findall(r"\d+", CITATION.sub("", sentence)))
        if figures and not figures <= set(re.findall(r"\d+", all_text)):
            continue
        spoken = set(WORD.findall(CITATION.sub("", sentence).lower())) & NUMBER_WORDS
        if spoken and not spoken <= set(WORD.findall(all_text.lower())):
            continue                                        # "da due a quattordici" when the excerpt says 2-4
        ref = CITATION.search(sentence)
        if not ref:
            sentence = re.sub(r"([.!?]*)$", rf" [{best}]\1", sentence, count=1)
        else:
            cited = int(ref.group(1).split(",")[0])
            # The model cited one passage but another supports the sentence clearly better: fix it.
            if 1 <= cited <= len(scores) and scores[best - 1] - scores[cited - 1] >= MISCITED:
                sentence = CITATION.sub("", sentence).rstrip()
                sentence = re.sub(r"([.!?]*)$", rf" [{best}]\1", sentence, count=1)
        kept.append(sentence)
    if judged and not any(len(_terms(CITATION.sub("", k))) >= MIN_TERMS for k in kept):
        return ""                                           # every substantive sentence was unsupported
    return " ".join(kept)


def _stems(text: str) -> set[str]:
    """Content words cut to 4 letters: loose enough that "dura" finds "Durata"."""
    return {w[:4] for w in WORD.findall(text.lower()) if len(w) >= 4 and w not in STOPWORDS}


def extract(question: str, hits: list[dict], limit: int = 2) -> Answer | None:
    """The passage lines that best match the question, quoted as written.

    The fallback for when the model refuses or writes something the excerpts do not support. It cannot
    invent anything, and it stays silent unless a line shares at least half of the question's content
    words (and at least two of them), so an absent topic still gets "Not in the vault.".
    """
    wanted = _stems(question)
    # Every line about a note repeats its name, so the name cannot tell lines apart: match on the rest.
    wanted = wanted - set().union(*(_stems(h["title"]) for h in hits)) or wanted
    if not wanted:
        return None
    scored: list[tuple[float, int, int, str]] = []
    for n, hit in enumerate(hits, 1):
        for line in (ln.strip() for ln in SENTENCE.split(plain(hit["text"]))):
            if len(line) < 12 or "http" in line or line.startswith(("import ", "from ", "python")):
                continue
            matched = len(wanted & _stems(line))
            if matched >= min(2, len(wanted)) and matched / len(wanted) >= GROUNDED:
                scored.append((matched / len(wanted), -len(line), n, line[:240]))
    chosen, seen = [], set()
    for score, _, n, line in sorted(scored, reverse=True):
        if line not in seen:
            seen.add(line)
            chosen.append((n, line))
        if len(chosen) == limit:
            break
    if not chosen:
        return None
    text = " ".join(f"{line.rstrip()} [{n}]" for n, line in sorted(chosen))
    return replace(_check(text, hits), extractive=True)


def _check(text: str, hits: list[dict]) -> Answer:
    if REFUSAL.search(text):                                # the model declined: that is "not found", whatever it cites
        text = ""
    if text and not NOT_FOUND_ANYWHERE.search(text):        # the model may translate the refusal ("Non in the vault.")
        text = ground(text, hits)
    if not text or NOT_FOUND_ANYWHERE.search(text):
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
    if not hits or unknown_names(question, hits):
        return Answer(NOT_FOUND, found=False)               # nothing to read: don't ask the model
    overhead = estimate_tokens(SYSTEM + PROMPT.format(context="", question=question))
    budget = max(context_tokens - max_tokens - overhead - MARGIN_TOKENS, 100)
    hits, context = fit(hits, budget)
    text = llm.generate(PROMPT.format(context=context, question=question), system=SYSTEM,
                        max_tokens=max_tokens, temperature=0.1, interactive=True)
    answer = _check(text.strip(), hits)
    if not answer.found:                                    # refused, or nothing it wrote was supported
        return extract(question, hits) or answer
    return answer
