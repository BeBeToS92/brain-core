import os
from pathlib import Path

import pytest

from brain_core.search.indexer import Indexer

NOTES = {
    "Search Engines.md": """---
title: Search Engines
type: reference
tags: [domain/tech, type/reference]
created: 2026-10-01
---
# Search Engines

BM25 is the ranking function behind SQLite FTS5. See [[Ranking]] and [[Missing Note]].

## Tokenizers

The unicode61 tokenizer with remove_diacritics handles accents.
""",
    "Ranking.md": "# Ranking\n\nReciprocal rank fusion merges two rankings. Back to [[Search Engines|engines]].\n",
    "Italiano/Perché.md": """---
title: Perché funziona
lang: it
tags: [domain/home]
---
Il perché delle cose: la caffettiera è sul fuoco.
""",
    "00-Inbox/2026-10-27 0900 Comprare latte.md": "---\ntype: text\ntags:\n  - inbox\n  - telegram\n---\n\nComprare latte\n",
    "Templates/MOC.md": "---\ntitle: {{title}}\n---\n# {{date}} ranking template\n",
    ".obsidian/workspace.md": "ranking in obsidian config\n",
    ".stversions/Old.md": "ranking in old versions\n",
    "Ranking.sync-conflict-20261001-123456-ABCDEF.md": "ranking conflict copy\n",
    "notes.txt": "ranking in a text file\n",
    "03-Resources/Attachments/diagram.png": "PNGDATA",
}


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    for rel, content in NOTES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))   # LF on every OS
    return root.resolve()


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "brain.db"


@pytest.fixture
def indexer(vault: Path, db_path: Path) -> Indexer:
    idx = Indexer(vault=vault, db_path=db_path, exclude=("Templates",))
    idx.scan()
    return idx


def touch_later(p: Path) -> None:
    """Make sure the indexer sees a new mtime even on coarse-grained filesystems."""
    st = p.stat()
    os.utime(p, (st.st_atime + 5, st.st_mtime + 5))
