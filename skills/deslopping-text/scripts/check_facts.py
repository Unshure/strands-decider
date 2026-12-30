"""List the facts a rewrite dropped or added: code, links, URLs, paths and numbers.

A rewrite in the skill's loop says the same thing and keeps its facts word for word. Every code
block, inline code span, link target, URL, file path and number in the original should still
appear in the rewrite exactly as written, and the rewrite should add none.

    python skills/deslopping-text/scripts/check_facts.py original.md rewrite.md

Prints each dropped or added fact with its file and line, and exits 1 if there is any, else 0.
A fact counts as kept if it appears at least once, so merging two mentions is fine. Numbers are
digits or the words two to twelve; the numbers of a numbered list do not count. Names,
decisions and caveats are not checked: read the rewrite for those. Needs only the standard
library.
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path

Fact = tuple[str, str]
"""`(kind, value)`, such as `("path", "docs/a.md")`."""

_FENCED_CODE = re.compile(
    r"^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,}).*?^[ \t]*(?:>[ \t]*)*\1[ \t]*$", re.DOTALL | re.MULTILINE
)
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)((?:[^\n]|\n(?![ \t]*\n))+?)(?<!`)\1(?!`)")
"""An inline code span, which may wrap onto the next line. It ends at a run of backticks as
long as the run it opens with, so the code can hold a shorter run."""
_QUOTE = re.compile(r"[ \t]*(?:>[ \t]?)+")
"""The quote markers in front of a line, such as `> ` or `> > `."""
_LINK_TARGET = re.compile(r"\]\(\s*<?([^\s<>()]+)")
_URL = re.compile(r"https?://[^\s<>()\[\]\"'`]+")
_SLASHED = re.compile(r"(?<![\w/.~-])[\w.~/-]*/[\w.~/-]*")
_FILE_NAME = re.compile(
    r"(?<![\w/.~-])[\w-]+\.(?:c|cfg|cpp|css|csv|go|h|html|ini|ipynb|java|js|json|jsonl|jsx|kt"
    r"|md|mdx|py|rb|rs|sh|sql|toml|ts|tsx|txt|xml|ya?ml)\b"
)
_LIST_NUMBER = re.compile(r"[ \t]*(?:>[ \t]*)*(\d+)[.)][ \t]")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*%?")
_NUMBER_WORD = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", re.IGNORECASE
)
_TRAILING = ".,;:!?"
"""Sentence punctuation that can follow a URL or a path but is not part of it."""


def _link(match: re.Match[str]) -> Fact:
    """A markdown link's target. A web address counts as a URL, so linking one keeps it."""
    target = match.group(1)
    return ("url" if _URL.match(target) else "link", target)


def _path(match: re.Match[str]) -> Fact | None:
    """A slashed word is a path if it starts like one, has two slashes, or ends in a file name,
    so "and/or" and "interrupt/resume" are not paths."""
    token = match.group().rstrip(_TRAILING)
    if not any(c.isalnum() for c in token):
        return None
    if token.startswith(("/", "./", "../", "~/")) or token.count("/") >= 2:
        return ("path", token)
    return ("path", token) if _FILE_NAME.fullmatch(token.rsplit("/", 1)[-1]) else None


def _code_block(match: re.Match[str]) -> Fact:
    """A fenced code block without the indent or quote markers around it, so moving it into a
    list item or a quote keeps it."""
    block = match.group()
    quote = _QUOTE.match(block)
    if quote:
        markers = rf"^[ \t]*(?:>[ \t]?){{{quote.group().count('>')}}}"
        block = re.sub(markers, "", block, flags=re.MULTILINE)
    return ("code block", textwrap.dedent(block).strip())


def _number(match: re.Match[str]) -> Fact | None:
    """A number, unless it numbers a list item: that is layout, not a fact."""
    line_start = match.string.rfind("\n", 0, match.start()) + 1
    item = _LIST_NUMBER.match(match.string, line_start)
    return None if item and item.start(1) == match.start() else ("number", match.group())


_READERS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], Fact | None]], ...] = (
    (_FENCED_CODE, _code_block),
    (_INLINE_CODE, lambda m: ("code", re.sub(r"\s*\n\s*", " ", m.group(2)).strip())),
    (_LINK_TARGET, _link),
    (_URL, lambda m: ("url", m.group().rstrip(_TRAILING))),
    (_SLASHED, _path),
    (_FILE_NAME, lambda m: ("path", m.group())),
    (_NUMBER, _number),
    (_NUMBER_WORD, lambda m: ("number", m.group().lower())),
)
"""Each kind of fact and how to read it, in order. A reader that returns None leaves the match
in the text."""


def _take(
    text: str,
    pattern: re.Pattern[str],
    read: Callable[[re.Match[str]], Fact | None],
    found: dict[Fact, int],
) -> str:
    """Add each fact `read` finds to `found`, with its line, and blank it out of the text.
    Blanking keeps the newlines and offsets, so later lines still count right."""

    def blank(match: re.Match[str]) -> str:
        fact = read(match)
        if fact is None:
            return match.group()
        found.setdefault(fact, text.count("\n", 0, match.start()) + 1)
        return re.sub(r"[^\n]", " ", match.group())

    return pattern.sub(blank, text)


def facts(text: str) -> dict[Fact, int]:
    """Each fact in `text`, with the line it first appears on. Each kind is blanked out before
    the next is read, so a URL is not also read as a path, nor a path as a number."""
    found: dict[Fact, int] = {}
    for pattern, read in _READERS:
        text = _take(text, pattern, read, found)
    return found


def _show(kind: str, value: str) -> str:
    """A fact as one line: a code block as its fence and first line of code."""
    if kind == "code":
        return f"`{value}`"
    if kind != "code block":
        return value
    lines = [line for line in value.splitlines() if line.strip()]
    shown = " ".join(lines[:2]) + (" ..." if len(lines) > 2 else "")
    return shown if len(shown) <= 100 else shown[:97] + "..."


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("original", type=Path)
    parser.add_argument("rewrite", type=Path)
    args = parser.parse_args(argv)

    before, after = facts(args.original.read_text()), facts(args.rewrite.read_text())
    dropped = sorted(before.keys() - after.keys(), key=lambda fact: (before[fact], fact))
    added = sorted(after.keys() - before.keys(), key=lambda fact: (after[fact], fact))
    for label, path, lines, items in (
        ("dropped", args.original, before, dropped),
        ("added", args.rewrite, after, added),
    ):
        for kind, value in items:
            print(f"{path}:{lines[kind, value]}: {label} {kind}: {_show(kind, value)}")
    if not dropped and not added:
        print(f"all {len(before)} facts kept" if before else "no facts to check")
        return 0
    print(f"kept {len(before) - len(dropped)} of {len(before)} facts, added {len(added)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
