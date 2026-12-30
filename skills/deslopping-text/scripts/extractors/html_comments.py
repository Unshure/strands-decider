"""`<!-- -->` comments in HTML, XML and component files (Vue, Svelte).

Only comments that start a line count. The text of the page itself is not read: in a template
it is mostly UI strings, not explanation. Vue and Svelte `<script>` comments are not read yet.
"""

from __future__ import annotations

import re

from ._common import Block, anchor, comment_prose, unique

SUFFIXES = (".html", ".htm", ".xml", ".xsd", ".xsl", ".svg", ".vue", ".svelte", ".plist")
NAMES = ()

_OPEN = re.compile(r"^\s*<!--")
_TAGLIKE = re.compile(r"^\s*(?:<!--|-->)")


def extract(source: str) -> list[Block]:
    lines = source.splitlines()
    blocks: list[Block] = []
    seen_code = False
    i = 0
    while i < len(lines):
        if not _OPEN.match(lines[i]):
            if lines[i].strip():
                seen_code = True
            i += 1
            continue
        start = i
        body = re.sub(r"^\s*<!--", "", lines[i], count=1)
        inner: list[str] = []
        while True:
            if "-->" in body:
                inner.append(body.split("-->", 1)[0])
                i += 1
                break
            inner.append(body)
            i += 1
            if i >= len(lines):
                break
            body = lines[i]
        text = comment_prose(s.removeprefix(" ") for s in _dedent(inner))
        if text:
            key = "top of file" if not seen_code else f"above `{anchor(lines, i, _TAGLIKE)}`"
            blocks.append(Block(key, "comment", text, start + 1))
    return unique(blocks)


def _dedent(lines: list[str]) -> list[str]:
    """Strip the indent every line of an HTML comment shares, so only extra indent is code."""
    rest = [s for s in lines[1:] if s.strip()]
    common = min((len(s) - len(s.lstrip()) for s in rest), default=0)
    return [lines[0], *(s[common:] for s in lines[1:])] if lines else lines
