"""Eval for /ask. Run from the brain-core dir with .env loaded:

    python scripts/ask_eval.py [--recall] [--it] [--only SUBSTRING] [--fails]

--recall   no model: does the context handed to the model contain the key fact? (retrieval quality)
--it       only the Italian questions
--seeds N  N seeds per question (hailo-ollama ignores the seed, so this gives identical runs; leave at 1)

A case passes when the answer is found, cites a note whose title contains one of `titles`, cites no
invented number, and matches the `must` regex (a key fact, so a fluent wrong answer fails).
A case with titles=None is an absent topic: the answer must be "Not in the vault.".
"""
import re
import sys
import time

from brain_core import ask as rag
from brain_core.cli import _indexer_embedder
from brain_core.config import load_config
from brain_core.llm import get_llm
from brain_core.search import db

# (question, titles | None, must-regex | None)
CASES = [
    # Italian questions, Italian notes
    ("Chi è il designer di Pandemic?", ("Pandemic",), r"leacock"),
    ("Quanti giocatori può avere Pandemic?", ("Pandemic",), r"2\s*[-–a]\s*4|da 2 a 4"),
    ("Chi ha pubblicato Galaxy Trucker?", ("Galaxy Trucker",), r"czech games"),
    ("Quanto dura una partita a Galaxy Trucker?", ("Galaxy Trucker",), r"60"),
    ("Di che anno è Heat: Pedal to the Metal?", ("Heat",), r"2022"),
    ("Che tipo di gioco è Pandemic, competitivo o cooperativo?", ("Pandemic",), r"cooperativ"),
    # English question, Italian note (cross-language)
    ("Who designed Galaxy Trucker?", ("Galaxy Trucker",), r"chv[aá]til"),
    ("Who publishes Heat: Pedal to the Metal?", ("Heat",), r"days of wonder"),
    # English, tech notes
    ("How much onboard memory does the Hailo-10H have?", ("Hailo",), r"4\s*gb"),
    ("What is the Phase 5 gate?", ("Phase 5",), r"hardware|verif"),
    ("Why does Whisper stay on the CPU?", ("Phase 5", "Phase 7"), r"swap|contention|contend"),
    ("Why not yaml.safe_load the frontmatter?", ("Phase 5",), r"comment|alphabet|round-trip|roundtrip"),
    ("How big is the context window of the published Hailo LLMs?", ("Phase 5", "architecture", "Phase 2"), r"2048|2 ?k"),
    ("What must enrich never do to a note body?", ("Phase 5", "architecture"), r"touch|modif|change"),
    # Italian, prose and tables (Palio notes)
    ("Qual è il budget per gli strumenti di pubblicazione social?", ("Strumenti di pubblicazione",), r"0\s*€|nessun|zero"),
    ("Quale strumento è consigliato per programmare i post?", ("Strumenti di pubblicazione",), r"meta business"),
    ("Quanto costa Mixpost Pro?", ("Strumenti di pubblicazione",), r"299"),
    ("Quanto deve essere grande almeno un QR code stampato?", ("Pack adesivi",), r"2\s*[×x]\s*2"),
    ("Perché non si mette il QR su ogni adesivo?", ("Pack adesivi",), r"rovina|estetic|cartoncino|scansion|portatile"),
    ("Quanti soggetti ha il pack adesivi?", ("Pack adesivi",), r"\b6\b|sei"),
    ("In che data esce il Reel dell'intervista doppia?", ("Intervista doppia",), r"13"),
    ("Quanti colori di stampa sono consigliati per le palline di Natale?", ("Palline di Natale",), r"1\s*[-–]\s*4"),
    # Italian, boardgame fact boxes
    ("Chi ha pubblicato Echoes of Time?", ("Echoes of Time",), r"cranio"),
    ("Di che anno è Zombicide: Black Plague?", ("Zombicide",), r"2015"),
    ("Quanto dura una partita a Zombicide: Black Plague?", ("Zombicide",), r"60\s*[-–]\s*180|180"),
    ("Quanti giocatori può avere Ticket to Ride?", ("Ticket to Ride",), r"2\s*[-–]\s*5"),
    ("Chi è il designer di Ticket to Ride?", ("Ticket to Ride",), r"moon"),
    # Absent topics: must say "Not in the vault."
    ("What is the capital of Mongolia?", None, None),
    ("What is the recipe for carbonara?", None, None),
    ("Qual è la ricetta del tiramisù?", None, None),
    ("Chi ha vinto i mondiali di calcio del 2018?", None, None),
    ("Quanto costa una PlayStation 5?", None, None),
    ("Come si prepara il risotto alla milanese?", None, None),
    # Near misses: the right domain, the wrong subject
    ("Who designed Catan?", None, None),
    ("Quanti giocatori può avere Carcassonne?", None, None),
]


def context_for(con, emb, cfg, q):
    hits = rag.retrieve(con, q, emb, cfg.ask_chunks)
    overhead = rag.estimate_tokens(rag.SYSTEM + rag.PROMPT.format(context="", question=q))
    budget = max(cfg.context_tokens - cfg.ask_max_tokens - overhead - rag.MARGIN_TOKENS, 100)
    return rag.fit(hits, budget)


ITALIAN = re.compile(r"\b(il|lo|la|le|gli|di|che|è|quanto|quanti|quanta|chi|come|perché|per|un|una|non|nel|nella|dei|delle|qual|quale|ha|può|avere|sono|del|della|dell|al|alla|anno|data|partita|giocatori|dura|esce)\b", re.I)
ENGLISH = re.compile(r"\b(the|is|are|of|and|with|that|this|which|for|it|to)\b", re.I)


def is_italian(q):
    return len(ITALIAN.findall(q)) >= 2


def wrong_language(q, a):
    """An Italian question answered with English sentences (the "Not in the vault." fallback is exempt)."""
    return is_italian(q) and a.found and not a.extractive and len(ENGLISH.findall(a.answer)) >= 2


def judge(a, titles, must, q=""):
    if titles is None:
        return (not a.found), "answered an absent topic"
    if not a.found:
        return False, "said not found"
    if wrong_language(q, a):
        return False, "answered in English"
    if a.uncited or a.invalid:
        return False, "uncited" if a.uncited else "invalid citation"
    cited = [s.title for s in a.sources]
    if not any(w in c for w in titles for c in cited):
        return False, "wrong source"
    if must and not re.search(must, a.answer, re.I):
        return False, "missing key fact /{}/".format(must)
    return True, ""


def main():
    cfg = load_config()
    con = db.connect(cfg.db, readonly=True)
    emb = _indexer_embedder(cfg)
    args = sys.argv[1:]
    only = args[args.index("--only") + 1].lower() if "--only" in args else None
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 1
    cases = [c for c in CASES if not only or only in c[0].lower()]
    if "--it" in args:
        cases = [c for c in cases if is_italian(c[0])]

    if "--recall" in args:
        got = total = 0
        for q, titles, must in cases:
            hits, context = context_for(con, emb, cfg, q)
            if titles is None:
                names = rag.unknown_names(q, hits)
                print("{}  absent topic, gate {}: {}".format("ok  " if names else "..  ", "fires" if names else "silent", q))
                continue
            total += 1
            has = bool(re.search(must, rag.plain(context), re.I)) if must else True
            got += has
            print("{}  {}  [{}]".format("ok  " if has else "MISS", q, ", ".join(h["title"][:18] for h in hits)))
        print("\nCONTEXT RECALL {}/{}".format(got, total))
        return

    from brain_core.llm import GuardedLLM
    from brain_core.llm.ollama import OllamaLLM

    llms = [GuardedLLM(OllamaLLM(cfg.ollama_url, cfg.ollama_model, context_tokens=cfg.context_tokens, seed=42 + i))
            for i in range(seeds)]
    passed = total = 0
    slowest = 0.0
    for q, titles, must in cases:
        results = []
        for llm in llms:
            t = time.time()
            a = rag.ask(con, llm, q, emb, chunks=cfg.ask_chunks,
                        context_tokens=cfg.context_tokens, max_tokens=cfg.ask_max_tokens)
            slowest = max(slowest, time.time() - t)
            good, why = judge(a, titles, must, q)
            results.append((good, why, a))
        n = sum(r[0] for r in results)
        passed += n
        total += len(results)
        if n == len(results) and "--fails" in args:
            continue
        print("\n{}/{}  {}".format(n, len(results), q))
        for good, why, a in results[:1] if n == len(results) else [r for r in results if not r[0]][:2]:
            print("   {} {}  cited={}".format("PASS" if good else "FAIL", why, [s.title[:22] for s in a.sources]))
            print("   A:", a.answer.replace("\n", " ")[:230])
    print("\nSCORE {}/{} = {:.0%}  slowest {:.0f}s".format(passed, total, passed / total, slowest))


main()
