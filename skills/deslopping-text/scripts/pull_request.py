"""Read a GitHub pull request with the `gh` CLI, and match its old and new doc blocks."""

from __future__ import annotations

import difflib
import json
import re
import subprocess
import urllib.parse
from dataclasses import dataclass, field

import extractors
from extractors import Block

SIMILAR = 0.5
"""How alike, from 0 to 1, an unmatched new block and an old one must be to count as one block."""


def gh(*args: str) -> str:
    result = subprocess.run(["gh", *args], capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise SystemExit(f"gh {' '.join(args[:2])} failed: {result.stderr.strip()}")
    return result.stdout


def parse_target(pr: str, repo: str | None) -> tuple[str, int]:
    """`OWNER/REPO` and the PR number, from a PR URL or from a number and `--repo`."""
    m = re.match(r"https?://github\.com/([^/]+/[^/]+)/pull/(\d+)", pr)
    if m:
        return m.group(1), int(m.group(2))
    if not pr.isdigit():
        raise SystemExit(f"not a PR number or URL: {pr}")
    if repo is None:
        repo = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner").strip()
    return repo, int(pr)


@dataclass(frozen=True)
class PullRequest:
    repo: str
    number: int
    url: str
    base: str  # the merge base, so only what the PR changed counts
    head: str
    body: str = field(default="", repr=False)  # the description


def load_pr(repo: str, number: int) -> PullRequest:
    info = json.loads(gh("api", f"repos/{repo}/pulls/{number}"))
    head = info["head"]["sha"]
    try:
        base = gh(
            "api",
            f"repos/{repo}/compare/{info['base']['sha']}...{head}",
            "--jq",
            ".merge_base_commit.sha",
        ).strip()
    except SystemExit:
        base = info["base"]["sha"]
    return PullRequest(repo, number, info["html_url"], base, head, info.get("body") or "")


def changed_files(pr: PullRequest) -> list[tuple[str, str, str]]:
    """`(path, status, previous_path)` for every file in the PR that an extractor handles."""
    out = gh(
        "api",
        f"repos/{pr.repo}/pulls/{pr.number}/files",
        "--paginate",
        "--jq",
        ".[] | [.filename, .status, (.previous_filename // .filename)] | @tsv",
    )
    files = [tuple(line.split("\t")) for line in out.splitlines() if line]
    return [f for f in files if extractors.for_path(f[0]) is not None]


def file_at(repo: str, path: str, ref: str) -> str:
    quoted = urllib.parse.quote(path)
    return gh(
        "api",
        "-H",
        "Accept: application/vnd.github.raw+json",
        f"repos/{repo}/contents/{quoted}?ref={ref}",
    )


def _same(a: str, b: str) -> bool:
    return a.split() == b.split()


def pair_blocks(old: list[Block], new: list[Block]) -> list[tuple[Block, Block | None]]:
    """Every new block that the PR added or changed, with its old version if it had one.

    Blocks match by key first. A new block with no key match takes the most similar unmatched
    old block of the same kind, if the two are at least `SIMILAR` alike: that keeps a comment
    whose code line below was edited, or a renamed function's docstring, as "changed".
    """
    by_key = {b.key: b for b in old}
    used: set[str] = set()
    pairs: list[tuple[Block, Block | None]] = []
    unmatched: list[Block] = []
    for b in new:
        if b.key in by_key:
            used.add(b.key)
            pairs.append((b, by_key[b.key]))
        else:
            unmatched.append(b)
    for b in unmatched:
        best, best_ratio = None, SIMILAR
        for o in old:
            if o.key in used or o.kind != b.kind:
                continue
            ratio = difflib.SequenceMatcher(None, o.text.split(), b.text.split()).ratio()
            if ratio >= best_ratio:
                best, best_ratio = o, ratio
        if best is not None:
            used.add(best.key)
        pairs.append((b, best))
    return [(b, o) for b, o in pairs if o is None or not _same(o.text, b.text)]
