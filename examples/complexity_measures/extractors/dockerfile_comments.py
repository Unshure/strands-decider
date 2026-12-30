"""Comment blocks in Dockerfiles. Parser directives (`# syntax=`, `# escape=`) are skipped."""

from __future__ import annotations

from ._common import Block, hash_comment_blocks

SUFFIXES = (".dockerfile",)
NAMES = ("Dockerfile", "Containerfile")
"""Also matches `Dockerfile.dev` and the like: see `extractors.for_path`."""


def extract(source: str) -> list[Block]:
    return hash_comment_blocks(source)
