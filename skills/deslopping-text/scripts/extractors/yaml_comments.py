"""Comment blocks in YAML, such as GitHub workflows.

Only full-line comments count, which also covers the comments inside a `run: |` script.
A `#` inside a quoted value is never at the start of a line, so it is not taken.
"""

from __future__ import annotations

from ._common import Block, hash_comment_blocks

SUFFIXES = (".yml", ".yaml")
NAMES = ()


def extract(source: str) -> list[Block]:
    return hash_comment_blocks(source)
