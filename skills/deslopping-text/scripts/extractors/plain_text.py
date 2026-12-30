"""Plain text, reStructuredText and AsciiDoc, one block per heading.

A heading is a line underlined with a run of one punctuation character (reStructuredText,
and Markdown's setext style), or an AsciiDoc `= Title` line. Each block is keyed by its
heading; text before the first heading is the `intro`. Indented lines are dropped as code
or directive bodies, unless they continue a list item, and so are `..` directive lines.
Paragraphs that do not read as prose, such as a list of package names in a `.txt` file, are
dropped too.
"""

from __future__ import annotations

import re

from ._common import Block, comment_prose, looks_like_prose, unique

SUFFIXES = (".txt", ".text", ".rst", ".adoc", ".asciidoc")
NAMES = ("README", "CHANGELOG", "CHANGES", "CONTRIBUTING", "HISTORY", "NEWS", "AUTHORS")

_UNDERLINE = re.compile(r"""^([=\-~^"'`#*+_.:])\1{2,}\s*$""")
_ADOC_HEADING = re.compile(r"^={1,6}\s+(\S.*)$")
_DIRECTIVE = re.compile(r"^\.\.\s")
_ROLE = re.compile(r":\w+:`([^`]*)`")  # :ref:`text` -> text


def extract(source: str) -> list[Block]:
    lines = source.splitlines()
    blocks: list[Block] = []
    title, start, body = "intro", 0, []

    def close() -> None:
        text = comment_prose(body)
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if looks_like_prose(p, 0.6)]
        if paragraphs:
            blocks.append(Block(title, "section", "\n\n".join(paragraphs), start + 1))

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _UNDERLINE.match(line) and (not body or not body[-1].strip()):
            i += 1  # an overline, or a transition line
            continue
        adoc = _ADOC_HEADING.match(line)
        if adoc or (line.strip() and _UNDERLINE.match(nxt) and len(nxt.strip()) >= 3):
            close()
            title, start, body = (adoc.group(1) if adoc else line).strip(), i, []
            i += 1 if adoc else 2
            continue
        body.append("" if _DIRECTIVE.match(line) else _ROLE.sub(r"\1", line))
        i += 1
    close()
    return unique(blocks)
