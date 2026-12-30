"""Comment blocks in C and the languages that share its comment syntax.

This covers C, C++, CUDA, Rust, Go, Java, Kotlin, Scala, Swift, C#, Dart, PHP, JavaScript,
TypeScript, CSS, protobuf, shaders and Jenkinsfiles. It takes
runs of full-line `//` comments (including Rust's `///` and `//!`) and `/* ... */` blocks
(including `/** ... */` JSDoc and TSDoc) that start a line. A comment after code on the same
line is skipped.

In a `/** */` block, each `@param`, `@returns` or `@throws` tag starts its own paragraph and
keeps only its description, `@example` sections are dropped, and `{@link X}` becomes `X`.
Rust and Go doc comments are markdown, so their fenced examples are dropped later by the
scorer, like any fenced code.
"""

from __future__ import annotations

import re

from ._common import Block, anchor, comment_prose, inline_markdown, unique

SUFFIXES = (
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".cxx",
    ".hpp",
    ".hh",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".kts",
    ".swift",
    ".cs",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".css",
    ".scss",
    ".less",
    ".proto",
    ".scala",
    ".dart",
    ".groovy",
    ".gradle",
    ".php",
    ".jsonc",
    ".json5",
    ".sol",
    ".zig",
    ".m",
    ".mm",
    ".cu",
    ".cuh",
    ".metal",
    ".glsl",
    ".hlsl",
    ".wgsl",
)
NAMES = ("Jenkinsfile",)

_LINE = re.compile(r"^\s*//")
_OPEN = re.compile(r"^\s*/\*")
_COMMENTISH = re.compile(r"^\s*(?://|/\*|\*)")

_LINK_TAG = re.compile(r"\{@(?:link|linkcode|linkplain)\s+([^}|\s]+)(?:[\s|][^}]*)?\}")
_TAG = re.compile(r"^@(\w+)\s*(.*)$")
_TYPED_NAME = re.compile(r"^(?:\{[^}]*\}\s*)?(?:\[[^\]]*\]|[\w.$]+)\s*(?:-\s*)?")
_TYPE = re.compile(r"^\{[^}]*\}\s*")
_NAMED_TAGS = frozenset({"param", "arg", "argument", "property", "prop", "typeParam", "template"})
_DROPPED_TAGS = frozenset({"example", "see", "type", "typedef", "callback", "since", "version"})


def _jsdoc(lines: list[str]) -> list[str]:
    """`/** */` lines with each tag turned into a plain paragraph."""
    out: list[str] = []
    dropping = False
    for line in lines:
        body = _LINK_TAG.sub(r"\1", line.strip())
        m = _TAG.match(body)
        if m:
            tag, rest = m.groups()
            dropping = tag in _DROPPED_TAGS
            if not dropping:
                if tag in _NAMED_TAGS:
                    rest = _TYPED_NAME.sub("", rest, count=1)
                else:
                    rest = _TYPE.sub("", rest, count=1)
                out += ["", rest]
            continue
        if not dropping:
            out.append(_LINK_TAG.sub(r"\1", line))
    return out


def _block_lines(lines: list[str], i: int) -> tuple[list[str], int, bool]:
    """The inner lines of the `/* */` comment starting at line `i`, the line after it, and
    whether it is a `/**` doc comment."""
    first = lines[i]
    doc = first.lstrip().startswith("/**")
    body = re.sub(r"^\s*/\*\*?", "", first, count=1)
    inner: list[str] = []
    j = i
    while True:
        if "*/" in body:
            inner.append(body.split("*/", 1)[0])
            return inner, j + 1, doc
        inner.append(body)
        j += 1
        if j >= len(lines):
            return inner, j, doc
        body = re.sub(r"^\s*\*(?!/) ?", "", lines[j], count=1)


def extract(source: str) -> list[Block]:
    lines = source.splitlines()
    blocks: list[Block] = []
    seen_code = False

    def add(start: int, end: int, inner: list[str]) -> None:
        text = comment_prose(inner)
        if text:
            key = "top of file" if not seen_code else f"above `{anchor(lines, end, _COMMENTISH)}`"
            blocks.append(Block(key, "comment", inline_markdown(text), start + 1))

    i = 0
    while i < len(lines):
        line = lines[i]
        if _LINE.match(line):
            start, run = i, []
            while i < len(lines) and _LINE.match(lines[i]):
                run.append(re.sub(r"^\s*//[/!]?", "", lines[i], count=1).removeprefix(" "))
                i += 1
            add(start, i, run)
            continue
        if _OPEN.match(line):
            start = i
            inner, i, doc = _block_lines(lines, i)
            inner = [s.removeprefix(" ") for s in inner]
            add(start, i, _jsdoc(inner) if doc else inner)
            continue
        if line.strip():
            seen_code = True
        i += 1
    return unique(blocks)
