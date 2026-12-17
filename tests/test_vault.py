import os
from datetime import datetime

import pytest

from brain_core.api import vault as v


@pytest.mark.parametrize("rel", [
    "../../etc/passwd", "../outside.md", "/etc/passwd", "a/../../outside.md",
    "", "\x00.md", ".obsidian/app.md", "sub/.git/x.md",
])
def test_safe_path_rejects_traversal(vault, rel):
    with pytest.raises(v.InvalidPath):
        v.safe_path(vault, rel)


def test_safe_path_rejects_absolute_path_outside(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("x")
    with pytest.raises(v.InvalidPath):
        v.safe_path(vault, str(outside))


def test_safe_path_not_found_for_missing_or_non_md(vault):
    with pytest.raises(v.NotFound):
        v.safe_path(vault, "nope.md")
    with pytest.raises(v.NotFound):
        v.safe_path(vault, "notes.txt")
    with pytest.raises(v.NotFound):
        v.safe_path(vault, "Italiano")                       # a directory


def test_safe_path_ok(vault):
    assert v.safe_path(vault, "Italiano/Perché.md") == (vault / "Italiano/Perché.md").resolve()


def test_symlink_escape_is_blocked(vault, tmp_path):
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    (secret_dir / "passwd.md").write_text("root:x:0:0")
    try:
        os.symlink(secret_dir, vault / "escape", target_is_directory=True)
        os.symlink(secret_dir / "passwd.md", vault / "link.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    with pytest.raises(v.InvalidPath):
        v.safe_path(vault, "escape/passwd.md")
    with pytest.raises(v.InvalidPath):
        v.safe_path(vault, "link.md")


def test_media_path(vault):
    assert v.safe_media_path(vault, "03-Resources/Attachments/diagram.png").name == "diagram.png"
    with pytest.raises(v.NotFound):
        v.safe_media_path(vault, "Ranking.md")
    with pytest.raises(v.InvalidPath):
        v.safe_media_path(vault, "../x.png")


def test_save_note_rejects_stale_hash(vault):
    p = vault / "Ranking.md"
    _, h = v.read_note(p)
    p.write_text("changed on the phone\n", encoding="utf-8")   # Syncthing got there first
    with pytest.raises(v.Conflict):
        v.save_note(p, "my edit", h)
    assert p.read_text(encoding="utf-8") == "changed on the phone\n"


def test_save_note_writes_and_returns_new_hash(vault):
    p = vault / "Ranking.md"
    _, h = v.read_note(p)
    new = v.save_note(p, "line one\r\nline two\r\n", h)
    assert p.read_bytes() == b"line one\nline two\n"            # textarea CRLF normalised
    assert new == v.read_note(p)[1]
    assert not list(vault.glob(".*.brain-tmp"))


def test_append_line_adds_newline_if_missing(vault):
    p = vault / "Ranking.md"
    p.write_bytes(b"no trailing newline")
    v.append_line(p, "hello\nworld", now=datetime(2026, 10, 27, 9, 5))
    assert p.read_text(encoding="utf-8") == "no trailing newline\n- 09:05 hello world\n"


def test_append_line_creates_daily_with_header(vault):
    p = vault / "Daily/2026-10-27.md"
    now = datetime(2026, 10, 27, 8, 0)
    v.append_line(p, "first", now=now, header=v.daily_header(now, "2026-10-27"))
    text = p.read_text(encoding="utf-8")
    assert text.startswith("---\ntitle: 2026-10-27\n")
    assert "lang: it" in text and "status: active" in text
    assert text.endswith("- 08:00 first\n")


def test_append_empty_is_rejected(vault):
    with pytest.raises(ValueError):
        v.append_line(vault / "Ranking.md", "   \n ")
