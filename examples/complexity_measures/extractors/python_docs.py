"""Docstrings and comment blocks in Python.

Docstrings of the module, and of every class, function and method, are found with `ast` and
keyed by qualified name (`<module>`, `Class.method`). Runs of full-line `#` comments are found
with `tokenize`, so a `#` inside a string is never taken, and keyed by the code line below them.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize

from ._common import Block, anchor, comment_prose, inline_markdown, unique

SUFFIXES = (".py", ".pyi")
NAMES = ()


class ParseError(ValueError):
    """The file is not valid Python."""


def extract(source: str) -> list[Block]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ParseError(f"does not parse ({exc.msg}, line {exc.lineno})") from exc
    return docstrings(tree) + comments(source)


# --------------------------------------------------------------------------- docstrings


def docstrings(tree: ast.Module) -> list[Block]:
    found: list[Block] = []
    if doc := ast.get_docstring(tree):
        found.append(Block("<module>", "docstring", docstring_text(doc), tree.body[0].lineno))

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if doc := ast.get_docstring(child):
                    found.append(
                        Block(name, "docstring", docstring_text(doc), child.body[0].lineno)
                    )
                visit(child, name + ".")
            else:
                visit(child, prefix)  # defs under `if`, `try` and the like

    visit(tree, "")
    return unique(found)


_DOCTEST = re.compile(r"^\s*(>>>|\.\.\.)( |$)")
_SECTION = re.compile(
    r"^\s*(Args|Arguments|Parameters|Returns|Yields|Raises|Attributes|Examples?|Notes?|"
    r"See Also|References|Warnings?)\s*:?\s*$"
)
_UNDERLINE = re.compile(r"^\s*-{3,}\s*$")
_FIELD = re.compile(r"^\s*:(param|type|returns?|rtype|raises?)\b[^:]*:\s*")
_ENTRY = re.compile(r"^\s+[\w*][\w\s,*\[\]().|]*:\s")


def docstring_text(doc: str) -> str:
    """The prose of a docstring, with each section entry as its own paragraph.

    Doctest blocks and indented code are dropped. Section headers (`Args:`, numpy-style
    underlines) are dropped, and each entry under them, and each `:param x:` field, starts a
    paragraph so a parameter list is not read as one long sentence.
    """
    out: list[str] = []
    in_doctest = in_section = in_code = False
    prev_blank = True
    for line in doc.splitlines():
        stripped = line.strip()
        indented = line[:1] in (" ", "\t")
        if _DOCTEST.match(line):
            in_doctest = True
        elif in_doctest and stripped:
            pass  # doctest output
        elif _SECTION.match(line) or _UNDERLINE.match(line):
            in_doctest, in_section, in_code = False, True, False
            out.append("")
        elif _FIELD.match(line):
            in_doctest = False
            out.extend(["", _FIELD.sub("", line)])
        elif in_section and indented and _ENTRY.match(line):
            out.extend(["", stripped])
        elif not in_section and indented and (prev_blank or in_code):
            in_code = True  # an indented example block
        else:
            in_doctest = False
            if stripped and not indented:
                in_section = in_code = False
            out.append(line)
        prev_blank = not stripped
    return "\n".join(out)


# --------------------------------------------------------------------------- comments

_COMMENT_LINE = re.compile(r"^\s*#")


def comments(source: str) -> list[Block]:
    lines = source.splitlines()
    full_line: dict[int, str] = {}  # 0-based line -> comment text without the marker
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and not tok.line[: tok.start[1]].strip():
                full_line[tok.start[0] - 1] = tok.string[1:].removeprefix(" ")
    except (tokenize.TokenError, IndentationError):
        return []

    blocks: list[Block] = []
    first_code = next(
        (i for i, s in enumerate(lines) if s.strip() and i not in full_line), len(lines)
    )
    i = 0
    while i < len(lines):
        if i not in full_line or (i == 0 and lines[0].startswith("#!")):
            i += 1
            continue
        start, run = i, []
        while i in full_line:
            run.append(full_line[i])
            i += 1
        text = comment_prose(run)
        if text:
            key = (
                "top of file"
                if start < first_code
                else f"above `{anchor(lines, i, _COMMENT_LINE)}`"
            )
            blocks.append(Block(key, "comment", inline_markdown(text), start + 1))
    return unique(blocks)
