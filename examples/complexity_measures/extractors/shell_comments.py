"""Comment blocks in shell scripts. The shebang and `# shellcheck` directives are skipped."""

from __future__ import annotations

from ._common import Block, hash_comment_blocks

SUFFIXES = (".sh", ".bash", ".zsh")
NAMES = ()


def extract(source: str) -> list[Block]:
    return hash_comment_blocks(source, skip_first_line=True)
