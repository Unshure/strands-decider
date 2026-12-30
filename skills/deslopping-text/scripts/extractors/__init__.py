"""Find the prose in a file: docstrings, comment blocks, doc sections and patch messages.

One module per kind of file. Each has `SUFFIXES` and `NAMES` (exact file names, such as
`Dockerfile`) and `extract(source) -> list[Block]`. `for_path` picks the module for a path:
an exact name first, then the suffix, then a name prefix (`Dockerfile.dev`). A text file that
none of them claims goes to `fallback`, unless `fallback.skip` rules it out (binaries,
lockfiles, data). To add a file type, write a module with those three names and add it to
`EXTRACTORS`.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from types import ModuleType

from . import (
    c_comments,
    dash_comments,
    dockerfile_comments,
    fallback,
    hash_comments,
    html_comments,
    markdown_sections,
    mdx_sections,
    notebook_cells,
    patch_files,
    plain_text,
    python_docs,
    shell_comments,
    yaml_comments,
)
from ._common import Block

EXTRACTORS: tuple[ModuleType, ...] = (
    python_docs,
    c_comments,
    shell_comments,
    yaml_comments,
    dockerfile_comments,
    hash_comments,
    dash_comments,
    html_comments,
    markdown_sections,
    mdx_sections,
    plain_text,
    notebook_cells,
    patch_files,
)


class ExtractError(ValueError):
    """The file could not be read for prose, for example Python that does not parse."""


def for_path(path: str) -> ModuleType | None:
    """The extractor for `path`, `fallback` for other text files, or None to skip the file."""
    p = PurePosixPath(path)
    for module in EXTRACTORS:
        if p.name in module.NAMES:
            return module
    if fallback.skip(path):
        return None
    for module in EXTRACTORS:
        if p.suffix.lower() in module.SUFFIXES:
            return module
    for module in EXTRACTORS:  # Dockerfile.dev, Containerfile.base
        if any(p.name.startswith(name + ".") for name in module.NAMES):
            return module
    return fallback


def extract(path: str, source: str) -> list[Block]:
    module = for_path(path)
    if module is None:
        return []
    try:
        return module.extract(source)
    except python_docs.ParseError as exc:
        raise ExtractError(str(exc)) from exc


__all__ = ["EXTRACTORS", "Block", "ExtractError", "extract", "for_path"]
