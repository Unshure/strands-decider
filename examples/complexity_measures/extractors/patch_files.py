"""Patch and diff files: the patch's message, and the prose in the lines it adds.

The message is the text before the first diff: a `git format-patch` mail or a free-form
description. Mail headers other than `Subject:`, trailers such as `Signed-off-by:`, and the
diffstat after the `---` line are dropped. For each patched file, the added lines (`+`) of all
its hunks are put back together, with a break between hunks, and read by the extractor for
that file's type, so a C++ comment the patch adds is read as a C++ comment. Keys are
`path: key`, and `line` is the line in the patch file.
"""

from __future__ import annotations

import re

from ._common import Block, comment_prose, hash_comment_blocks, unique

SUFFIXES = (".patch", ".diff")
NAMES = ()

_DIFF_START = re.compile(r"^(?:diff --git |--- (?:a/|/dev/null)|Index: )")
_MAIL_HEADER = re.compile(r"^(?:From [0-9a-f]{7,}|From:|Date:|Message-Id:|To:|Cc:|In-Reply-To:)")
_SUBJECT = re.compile(r"^Subject:\s*(?:\[[^\]]*\]\s*)?")
_TRAILER = re.compile(r"^[A-Z][\w-]*-by:\s|^(?:Fixes|Closes|Change-Id|Link):\s")


def extract(source: str) -> list[Block]:
    lines = source.splitlines()
    first_diff = next((i for i, s in enumerate(lines) if _DIFF_START.match(s)), len(lines))
    blocks = _message(lines[:first_diff])
    blocks += _added(lines, first_diff)
    return unique(blocks)


def _message(lines: list[str]) -> list[Block]:
    out: list[str] = []
    for line in lines:
        if line.strip() == "---":
            break  # git format-patch: the diffstat follows
        if _MAIL_HEADER.match(line) or _TRAILER.match(line):
            continue
        if _SUBJECT.match(line):
            out += [_SUBJECT.sub("", line), ""]
            continue
        out.append(line)
    text = comment_prose(out)
    return [Block("patch message", "message", text, 1)] if text.strip() else []


def _added(lines: list[str], start: int) -> list[Block]:
    """The prose of each patched file's added lines."""
    from . import ExtractError, extract  # the registry imports this module

    # Per patched file: the new side of its hunks (context and added lines), the patch line of
    # each, and which of them the patch added.
    files: list[tuple[str, list[str], list[int], set[int]]] = []
    for i in range(start, len(lines)):
        line = lines[i]
        if line.startswith("+++ "):
            path = line[4:].split("\t")[0].strip()
            path = path[2:] if path.startswith("b/") else path
            files.append((path, [], [], set()))
        elif not files or line.startswith(("diff --git ", "--- ", "-", "\\")):
            continue
        elif line.startswith("@@"):
            new, origin = files[-1][1], files[-1][2]
            if new:
                new.append("")  # a break between hunks
                origin.append(i + 1)
        elif line.startswith(("+", " ")) or not line:
            path, new, origin, added = files[-1]
            if line.startswith("+"):
                added.add(len(new))
            new.append(line[1:])
            origin.append(i + 1)

    blocks: list[Block] = []
    for path, new, origin, added in files:
        if path == "/dev/null" or not added:
            continue
        text = "\n".join(new)
        try:
            found = extract(path, text)
        except ExtractError:
            # A hunk of Python is rarely a whole module, so `ast` fails on it: read its `#`
            # comment lines instead.
            found = hash_comment_blocks(text)
        for b in found:
            if b.line - 1 in added:  # only prose the patch adds
                blocks.append(Block(f"{path}: {b.key}", b.kind, b.text, origin[b.line - 1]))
    return blocks
