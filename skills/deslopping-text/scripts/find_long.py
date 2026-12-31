"""List the docstrings, comments and doc sections that are over a word limit.

    python skills/deslopping-text/scripts/find_long.py --diff origin/main
    python skills/deslopping-text/scripts/find_long.py --pr https://github.com/OWNER/REPO/pull/123
    python skills/deslopping-text/scripts/find_long.py src/ --max-words 100

With `--diff BASE`, only the blocks the current branch adds or changes count: the working
tree, uncommitted and untracked files included, against its merge base with `BASE`. With
`--pr`, only the blocks a GitHub PR adds or changes count, and the PR description counts too,
section by section; the PR is read with the `gh` CLI, and nothing is written to it. Paths may
be files or directories, read in full, and can be given with `--diff`, for example a drafted
PR description. In a git repository a directory lists only the files git tracks; elsewhere,
hidden directories, `node_modules`, `dist`, `build` and virtual environments are skipped.

Each line of the output is `WORDS  PATH:LINE  KIND  NAME`, longest first. `--json` prints the
same as a JSON list, with each block's text. `--out DIR` also writes each block's text to
`DIR/NN/original.txt`, the block in its file with the code around it to `DIR/NN/code.txt`, and
the list to `DIR/blocks.json`. The script never fails on long text: it lists candidates for a
shorter version.
"""

from __future__ import annotations

import argparse
import fnmatch
import itertools
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extractors
from extractors import ExtractError, markdown_sections

MAX_WORDS = 100
"""On 34 sampled docstrings, this limit flagged 10 of the 12 that reviewers judged too long,
and 9 that were not (https://github.com/strands-agents/harness-sdk/issues/7625)."""

_RST_CODE = re.compile(r"(?<!`)``(?!`)")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[`~]*[ \t]*$", re.M | re.S)
_INLINE = re.compile(r"`[^`\n]+`")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['\u2019.-][A-Za-z0-9]+)*")

KINDS = ("docstring", "comment", "section", "message")
SKIP_DIRS = {"node_modules", "dist", "build", "venv", "target", "__pycache__"}
DESCRIPTION = "PR description"


def word_count(text: str) -> int:
    """Words a reader reads: fenced code and URLs are dropped, inline code is one word."""
    t = _FENCE.sub(" ", _RST_CODE.sub("`", text))
    t = _INLINE.sub(" code ", t)
    t = _LINK.sub(r"\1", t)
    t = _URL.sub(" ", t)
    return len(_WORD.findall(t))


@dataclass(frozen=True)
class Long:
    path: str
    line: int
    kind: str
    name: str
    words: int
    text: str
    code: str = ""  # the block in its file, with the lines around it


def _git_files(directory: Path) -> list[Path] | None:
    result = subprocess.run(
        ["git", "-C", str(directory), "ls-files", "-z"], capture_output=True, text=True
    )
    if result.returncode:
        return None
    return [directory / f for f in result.stdout.split("\0") if f]


def _walk(directory: Path) -> list[Path]:
    files = []
    for root, dirs, names in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
        if Path(root, "pyvenv.cfg").exists():
            dirs[:] = []
            continue
        files += [Path(root, n) for n in names]
    return files


def local_files(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += _git_files(p) or _walk(p)
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"no such file or directory: {p}")
    return [f for f in out if f.is_file() and extractors.for_path(str(f)) is not None]


def _excluded(path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def from_paths(paths: Sequence[str], exclude: Sequence[str]) -> Iterable[tuple[str, list, str]]:
    for f in local_files(paths):
        if _excluded(str(f), exclude):
            continue
        try:
            source = f.read_text(errors="replace")
            yield str(f), extractors.extract(str(f), source), source
        except (ExtractError, UnicodeDecodeError) as exc:
            print(f"skipped {f}: {exc}", file=sys.stderr)


def from_pr(
    target: str, repo: str | None, exclude: Sequence[str]
) -> Iterable[tuple[str, list, str]]:
    from pull_request import changed_files, file_at, load_pr, pair_blocks, parse_target

    pr = load_pr(*parse_target(target, repo))
    if pr.body.strip():
        yield DESCRIPTION, markdown_sections.extract(pr.body), pr.body
    for path, status, previous in changed_files(pr):
        if status == "removed" or _excluded(path, exclude):
            continue
        try:
            source = file_at(pr.repo, path, pr.head)
            new = extractors.extract(path, source)
            old = (
                []
                if status == "added"
                else extractors.extract(previous, file_at(pr.repo, previous, pr.base))
            )
        except ExtractError as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
            continue
        yield path, [block for block, _ in pair_blocks(old, new)], source


def _git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd)
    if result.returncode:
        raise SystemExit(f"git {' '.join(args[:2])} failed: {result.stderr.strip()}")
    return result.stdout


def from_diff(base: str, exclude: Sequence[str]) -> Iterable[tuple[str, list, str]]:
    """Blocks the working tree adds or changes against its merge base with `base`."""
    from pull_request import pair_blocks

    root = Path(_git("rev-parse", "--show-toplevel").strip())
    try:
        merge_base = _git("merge-base", base, "HEAD", cwd=root).strip()
    except SystemExit as exc:
        raise SystemExit(f"no merge base between {base} and HEAD; try origin/main") from exc
    changes = []
    for line in _git("diff", "--name-status", "-M", merge_base, cwd=root).splitlines():
        status, *paths = line.split("\t")
        changes.append((status[0], paths[-1], paths[0]))
    for path in _git("ls-files", "--others", "--exclude-standard", cwd=root).splitlines():
        changes.append(("A", path, path))
    for status, path, previous in changes:
        if status == "D" or _excluded(path, exclude) or extractors.for_path(path) is None:
            continue
        try:
            source = (root / path).read_text(errors="replace")
            new = extractors.extract(path, source)
            old = (
                []
                if status == "A"
                else extractors.extract(
                    previous, _git("show", f"{merge_base}:{previous}", cwd=root)
                )
            )
        except ExtractError as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
            continue
        yield path, [block for block, _ in pair_blocks(old, new)], source


def _around(lines: list[str], block) -> str:
    """The block's lines in the file, with 3 lines before and 12 after, numbered."""
    start = max(block.line - 4, 0)
    end = min(block.line + len(block.text.splitlines()) + 14, len(lines))
    return "\n".join(f"{n + 1:>5}  {lines[n]}" for n in range(start, end))


def write_out(found: Sequence[Long], out: Path) -> None:
    """Each block to `out/NN/original.txt` and `code.txt`, and the list to `out/blocks.json`."""
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for n, x in enumerate(found, 1):
        d = out / f"{n:02d}"
        d.mkdir(exist_ok=True)
        (d / "original.txt").write_text(x.text.rstrip() + "\n")
        (d / "code.txt").write_text(f"{x.path}\n\n{x.code}\n")
        fields = {k: v for k, v in asdict(x).items() if k not in ("text", "code")}
        listing.append({"id": f"{n:02d}", **fields})
    (out / "blocks.json").write_text(json.dumps(listing, indent=1) + "\n")


def find(
    sources: Iterable[tuple[str, list, str]], max_words: int, kinds: Sequence[str]
) -> list[Long]:
    found = []
    for path, blocks, source in sources:
        lines = source.splitlines()
        for b in blocks:
            if b.kind not in kinds:
                continue
            n = word_count(b.text)
            if n > max_words:
                found.append(Long(path, b.line, b.kind, b.key, n, b.text, _around(lines, b)))
    return sorted(found, key=lambda x: (-x.words, x.path, x.line))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", help="files or directories to read")
    parser.add_argument("--diff", metavar="BASE", help="blocks changed since BASE, such as main")
    parser.add_argument("--pr", help="a GitHub PR URL, or a number with --repo")
    parser.add_argument("--repo", help="OWNER/REPO for a PR number")
    parser.add_argument("--max-words", type=int, default=MAX_WORDS, help="flag blocks over this")
    parser.add_argument(
        "--kind", action="append", choices=KINDS, help="only these kinds (repeatable)"
    )
    parser.add_argument(
        "--exclude", action="append", default=[], help="skip paths matching this glob"
    )
    parser.add_argument("--limit", type=int, help="keep only the N longest blocks")
    parser.add_argument("--json", action="store_true", help="print JSON, with each block's text")
    parser.add_argument("--out", type=Path, help="write each block's text under this folder")
    args = parser.parse_args(argv)
    if args.pr and (args.diff or args.paths):
        parser.error("--pr cannot be combined with --diff or paths")
    if not (args.pr or args.diff or args.paths):
        parser.error("give --diff BASE, --pr PR, or paths")
    sources: list[Iterable[tuple[str, list, str]]] = []
    if args.pr:
        sources.append(from_pr(args.pr, args.repo, args.exclude))
    if args.diff:
        sources.append(from_diff(args.diff, args.exclude))
    if args.paths:
        sources.append(from_paths(args.paths, args.exclude))
    found = find(itertools.chain(*sources), args.max_words, args.kind or KINDS)[: args.limit]
    if args.out:
        write_out(found, args.out)
    if args.json:
        print(json.dumps([asdict(x) for x in found], indent=1))
        return 0
    for x in found:
        print(f"{x.words:>5}  {x.path}:{x.line}  {x.kind}  {x.name}")
    print(f"{len(found)} blocks over {args.max_words} words", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
