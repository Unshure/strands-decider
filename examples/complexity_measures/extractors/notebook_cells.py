"""Jupyter notebooks: markdown cells as markdown sections, and `#` comments in code cells.

Cells have no line numbers in the file that matter to a reader, so `line` is the cell number.
Outputs are never read.
"""

from __future__ import annotations

import json

from . import markdown_sections, python_docs
from ._common import Block, unique

SUFFIXES = (".ipynb",)
NAMES = ()


def extract(source: str) -> list[Block]:
    try:
        cells = json.loads(source).get("cells", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    blocks: list[Block] = []
    for n, cell in enumerate(cells, start=1):
        text = cell.get("source", "")
        text = "".join(text) if isinstance(text, list) else str(text)
        if cell.get("cell_type") == "markdown":
            found = markdown_sections.extract(text)
        elif cell.get("cell_type") == "code":
            found = python_docs.comments(text)
        else:
            continue
        blocks += [Block(f"cell {n}: {b.key}", b.kind, b.text, n) for b in found]
    return unique(blocks)
