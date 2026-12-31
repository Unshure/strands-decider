"""Offline tests for the deslopping-text skill's length finder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills" / "deslopping-text" / "scripts")
)

import find_long


def test_word_count_skips_code_and_urls() -> None:
    text = (
        "Call `load_model()` to read [the guide](https://example.com/guide).\n"
        "See https://example.com for more.\n\n"
        "```python\nload_model('a', 'b', 'c')\n```\n"
    )
    # Call, code, to, read, the, guide, See, for, more
    assert find_long.word_count(text) == 9


def test_find_long_flags_only_blocks_over_the_limit(tmp_path: Path) -> None:
    long_doc = " ".join(["word"] * 30)
    (tmp_path / "mod.py").write_text(
        f'def short():\n    """A short docstring."""\n\n\ndef long():\n    """{long_doc}"""\n'
    )
    found = find_long.find(find_long.from_paths([str(tmp_path)], []), 20, find_long.KINDS)
    assert [(x.name, x.words, x.line) for x in found] == [("long", 30, 6)]


def test_find_long_excludes_paths(tmp_path: Path) -> None:
    (tmp_path / "test_mod.py").write_text('"""' + " ".join(["word"] * 30) + '"""\n')
    sources = find_long.from_paths([str(tmp_path)], ["*/test_*"])
    assert find_long.find(sources, 20, find_long.KINDS) == []


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_find_long_diff_reads_only_changed_blocks(tmp_path: Path, monkeypatch) -> None:
    long_doc = " ".join(["word"] * 30)
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "old.py").write_text(f'"""{long_doc}"""\n')
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "work")
    (tmp_path / "new.py").write_text(f'"""{long_doc} more"""\n')  # untracked
    monkeypatch.chdir(tmp_path)
    found = find_long.find(find_long.from_diff("main", []), 20, find_long.KINDS)
    assert [(x.path, x.words) for x in found] == [("new.py", 31)]


def test_find_long_out_writes_each_block(tmp_path: Path) -> None:
    block = find_long.Long("a.py", 3, "docstring", "f", 30, "Some text.")
    find_long.write_out([block], tmp_path / "out")
    assert (tmp_path / "out" / "01" / "code.txt").exists()
    assert (tmp_path / "out" / "01" / "original.txt").read_text() == "Some text.\n"
    listing = json.loads((tmp_path / "out" / "blocks.json").read_text())
    assert listing == [
        {"id": "01", "path": "a.py", "line": 3, "kind": "docstring", "name": "f", "words": 30}
    ]
