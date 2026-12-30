"""MDX files: markdown sections, with the MDX-only syntax removed first.

`import` and `export` statements are dropped, `{/* comments */}` are dropped, and each other
`{expression}` becomes inline code, so the scorer reads it as one word. JSX tags are removed by
the markdown extractor, which keeps the text between them. Fenced code is left alone. Dropped
lines are kept as blank lines, so line numbers still match the file.
"""

from __future__ import annotations

import re

from . import markdown_sections
from ._common import Block

SUFFIXES = (".mdx",)
NAMES = ()

_ESM = re.compile(r"^(?:import|export)\b")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_JSX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.DOTALL)
_EXPRESSION = re.compile(r"\{([^{}\n]+)\}")
_INLINE_CODE = re.compile(r"`[^`\n]+`")


def extract(source: str) -> list[Block]:
    return markdown_sections.extract(clean(source))


def clean(source: str) -> str:
    out: list[str] = []
    fence: str | None = None
    depth = 0  # open braces and parentheses of an import/export that spans lines
    for line in _strip_comments(source).splitlines():
        m = _FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)[0] * 3
        elif fence is not None and line.strip().startswith(fence):
            fence = None
        elif fence is None:
            if depth > 0 or _ESM.match(line):
                depth = max(depth + _balance(line), 0)
                line = ""
            else:
                line = _expressions(line)
        out.append(line)
    return "\n".join(out)


def _strip_comments(source: str) -> str:
    """Drop `{/* */}` comments, keeping their newlines so line numbers do not move."""
    return _JSX_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), source)


def _balance(line: str) -> int:
    return line.count("{") + line.count("(") - line.count("}") - line.count(")")


def _expressions(line: str) -> str:
    """`{x}` as inline code, except inside existing inline code."""
    parts = []
    last = 0
    for m in _INLINE_CODE.finditer(line):
        parts.append(_EXPRESSION.sub(r"`\1`", line[last : m.start()]))
        parts.append(m.group(0))
        last = m.end()
    parts.append(_EXPRESSION.sub(r"`\1`", line[last:]))
    return "".join(parts)
