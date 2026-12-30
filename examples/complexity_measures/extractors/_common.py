"""What every extractor shares: the `Block` it returns, and comment-to-prose cleanup."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    """One piece of prose in a file: a docstring, a comment block or a markdown section.

    `key` names the block so the old and new versions of a file can be matched: a qualified
    name for a docstring, the code line a comment sits above, or the heading path of a section.
    `text` is the prose with comment markers removed. Inline code keeps its backticks; the
    scorer replaces it later. `line` is where the block starts, 1-based.
    """

    key: str
    kind: str  # "docstring", "comment" or "section"
    text: str
    line: int


_LIST_ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_RULE = re.compile(r"^\s*([-=*#~_/+])\1{2,}\s*$")
_DIRECTIVE = re.compile(
    r"^\s*(?:!|-\*-|(?:shellcheck|noqa|type:|pylint:|pyright:|ruff:|fmt:|isort:|mypy:|eslint|"
    r"prettier-ignore|@ts-|istanbul |c8 |NOLINT|clang-format|syntax=|escape=|check=|go:|"
    r"\+build|nolint|region\b|endregion\b|"
    r"SPDX-License-Identifier|Copyright )).*",
    re.IGNORECASE,
)


def comment_prose(lines: Iterable[str]) -> str:
    """Comment lines, markers already removed, as prose paragraphs.

    Each line still has its own indent after the marker (`#   foo` gives `  foo`). An indented
    line is a code example and is dropped, unless it starts or continues a list item. Tool
    directives (`shellcheck`, `noqa`, a shebang) and separator lines are dropped too. Every
    dropped line ends the paragraph, so the sentences on each side of it do not merge.
    """
    out: list[str] = []
    in_list = False
    for line in lines:
        body = line.strip()
        if not body or _DIRECTIVE.fullmatch(body) or _RULE.match(body):
            out.append("")
            in_list = False
            continue
        indented = len(line) - len(line.lstrip()) >= 2
        if _LIST_ITEM.match(body):
            in_list = True
            out.append(body)
        elif indented and not in_list:
            out.append("")  # code example
        else:
            out.append(body)
    return "\n".join(out).strip("\n")


def anchor(lines: list[str], after: int, comment: re.Pattern[str]) -> str:
    """The first code line at or after index `after`, shortened, to name the block above it."""
    for line in lines[after:]:
        text = " ".join(line.split())
        if text and not comment.match(line):
            return text if len(text) <= 60 else text[:57] + "..."
    return "end of file"


def unique(blocks: list[Block]) -> list[Block]:
    """Make every key unique by numbering repeats in file order: `x`, `x (2)`, `x (3)`."""
    seen: dict[str, int] = {}
    out = []
    for b in blocks:
        seen[b.key] = seen.get(b.key, 0) + 1
        key = b.key if seen[b.key] == 1 else f"{b.key} ({seen[b.key]})"
        out.append(Block(key, b.kind, b.text, b.line))
    return out


_SENTENCE_END = re.compile(r"[.?!:](?:\s|$)")


def looks_like_prose(text: str, share: float = 0.7) -> bool:
    """True if at least `share` of the words are plain words and a sentence ends somewhere.

    Used where the file type is unknown, to tell prose from data, paths and commented-out code.
    """
    words = text.split()
    if not words or not _SENTENCE_END.search(text):
        return False
    plain = sum(w.strip(".,;:!?()\"'`").replace("-", "").replace("'", "").isalpha() for w in words)
    return plain / len(words) >= share


_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\](?:\([^)]*\)|\[[^\]]*\])")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_ADMONITION = re.compile(r"\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", re.IGNORECASE)


def inline_markdown(text: str) -> str:
    """Links become their text; images, HTML and `[!NOTE]` markers go."""
    text = _HTML_COMMENT.sub("", text)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    return _ADMONITION.sub("", text)


def hash_comment_blocks(source: str, skip_first_line: bool = False) -> list[Block]:
    """Runs of full-line `#` comments, for shell, YAML, Dockerfiles and the like.

    A blank line ends a run. A comment at the end of a code line is not prose worth scoring
    and is skipped. With `skip_first_line`, line 1 is ignored (a shebang).
    """
    return line_comment_blocks(source, "#", skip_first_line)


def line_comment_blocks(source: str, prefix: str, skip_first_line: bool = False) -> list[Block]:
    """Runs of full-line comments that start with `prefix` (`#`, `--`, `;`, `%`)."""
    marker = re.compile(r"^\s*" + re.escape(prefix))
    lines = source.splitlines()
    blocks: list[Block] = []
    run: list[str] = []
    start = 0
    seen_code = False

    def close(end: int) -> None:
        text = comment_prose(run)
        if text:
            key = "top of file" if not seen_code else f"above `{anchor(lines, end, marker)}`"
            blocks.append(Block(key, "comment", inline_markdown(text), start + 1))

    for i, line in enumerate(lines):
        if skip_first_line and i == 0 and line.startswith("#!"):
            continue
        if marker.match(line):
            if not run:
                start = i
            run.append(marker.sub("", line, count=1).lstrip(prefix[-1]).removeprefix(" "))
            continue
        if run:
            close(i)
            run = []
        if line.strip():
            seen_code = True
    if run:
        close(len(lines))
    return unique(blocks)
