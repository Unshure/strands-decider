"""Sections of markdown files, keyed by their heading path (`Design > Backends`).

Each heading starts a section, and a section's text runs to the next heading of any level, so
a long document is scored part by part and an edit shows up in the part it changed. Text
before the first heading is the `intro`. YAML front matter, tables, HTML, images and link
targets are dropped; link text is kept. Fenced code stays in for now: the scorer drops it.
"""

from __future__ import annotations

import re

from ._common import Block, inline_markdown, unique

SUFFIXES = (".md", ".markdown", ".mdx")
NAMES = ()

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE = re.compile(r"^\s*\|")
_REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s+\S")
_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")


def extract(source: str) -> list[Block]:
    lines = source.splitlines()
    i = 0
    if lines and lines[0].strip() == "---":  # front matter
        end = next((j for j in range(1, len(lines)) if lines[j].strip() == "---"), None)
        if end is not None:
            i = end + 1

    blocks: list[Block] = []
    path: list[tuple[int, str]] = []  # (level, title) of the headings above
    body: list[str] = []
    start = i
    fence: str | None = None

    def close() -> None:
        text = inline_markdown("\n".join(body)).strip("\n")
        if text.strip():
            key = " > ".join(t for _, t in path) or "intro"
            blocks.append(Block(key, "section", text, start + 1))

    for j in range(i, len(lines)):
        line = lines[j]
        m = _FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)[0] * 3
        elif fence is not None and line.strip().startswith(fence):
            fence = None
            body.append(line)
            continue
        if fence is not None:
            body.append(line)
            continue
        h = _HEADING.match(line)
        if not h and _SETEXT.match(line) and body and body[-1].strip() and j > i:
            # The line above was a setext heading (`Title` over `===`), not body text.
            title = body.pop().strip()
            h_level, h_title = (1 if line.strip()[0] == "=" else 2), title
        elif h:
            h_level, h_title = len(h.group(1)), inline_markdown(h.group(2)).strip()
        else:
            if not _TABLE.match(line) and not _REF_DEF.match(line):
                body.append(line)
            continue
        close()
        while path and path[-1][0] >= h_level:
            path.pop()
        path.append((h_level, h_title))
        body, start = [], j if h else j - 1  # link to the heading line
    close()
    return unique(blocks)
