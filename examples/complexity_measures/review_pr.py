"""Score the docs and comments a GitHub pull request adds or changes, and report them.

**Experimental.** Advisory only: the report never fails anything.

For each file the PR touches, an extractor from `extractors/` finds its prose:

- Python: docstrings, and `#` comment blocks
- C, C++, Rust, Go, Java, JavaScript, TypeScript, CSS and similar: `//` and `/* */` comment
  blocks, including Rust doc comments and JSDoc/TSDoc
- shell, YAML (GitHub workflows), Dockerfiles, TOML, Terraform, Makefiles, Ruby and similar:
  `#` comment blocks; SQL and Lua: `--` comment blocks; HTML and XML: `<!-- -->` comments
- markdown, reStructuredText and plain text: each section, by heading (tables are skipped)
- notebooks: markdown cells and code-cell comments
- patches: the patch message, and the prose in the lines the patch adds
- any other text file: `extractors/fallback.py` (binaries, lockfiles and data are skipped)

The PR description is scored too, by section, as a markdown file with no earlier version.

Old and new blocks are matched by name (a qualified name, the code line under a comment, or a
heading path), and failing that by similar text. Each added or changed block of at least
`--min-words` words is scored with `measure`. Shorter ones, such as one-line comments, are not
checked. The report lists each block's difficulty before and after (0-10, higher is harder),
and the sentences flagged in the new version that were not flagged in the old one.

    python examples/complexity_measures/review_pr.py https://github.com/OWNER/REPO/pull/123
    python examples/complexity_measures/review_pr.py 123 --repo OWNER/REPO --post

It writes `report.md` and `report.json` to `--out`. In a GitHub workflow, upload that folder
with `actions/upload-artifact`. `--post` creates the PR comment, or updates the one it made
before. It reads the PR and posts with the `gh` CLI, so it uses your `gh auth`.

The noun-used-as-a-verb check runs the decider with `strands-decider ask`, so no server is
needed. Every question in the PR goes into one `ask` call, because each call loads the model.
`--no-decider` skips it and runs only the parse-based checks. `--decider-url` uses a running
`strands-decider serve` instead. The inanimate-subject check never runs here: in docs,
"Returns the..." is normal.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import urllib.parse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extractors
from extractors import Block, ExtractError, markdown_sections
from measure import (
    DEFAULT_MODEL,
    LOAD_WEIGHTS,
    AskDecider,
    Candidate,
    Counts,
    Flag,
    HttpDecider,
    apply_answers,
    candidates,
    load_nlp,
    measure,
    prepare,
    report,
)

Decider = AskDecider | HttpDecider

MARKER = "<!-- complexity-measures:readability-report -->"
"""The first line of the PR comment, so a later run finds and updates it."""

MIN_WORDS = 25
"""Blocks shorter than this are not checked: one-line comments are not worth it, and scores
are noise on short text."""

MIN_LONG_ARCS = 5
"""A sentence is flagged for long-range dependencies at this many far-from-head words.

`measure` flags at 3, which is noisy on the short sentences comments have. The count still
goes into the score either way.
"""

DESCRIPTION = "PR description"
"""The `path` the report gives the PR description's sections."""

SIMILAR = 0.5
"""Two blocks whose names differ are the same block, edited, at this word-level similarity."""

WEIGHTS = {**LOAD_WEIGHTS, "inanimate_animate_pairs": 0.0}

COMMENT_LIMIT = 60_000
"""GitHub refuses comments over 65,536 characters."""

KIND_LABELS = {
    "long_dependency": "Long-range dependencies",
    "stacked_compound": "Stacked nouns",
    "object_relative": "Object relative clause",
    "denominal": "Noun used as a verb",
}


# --------------------------------------------------------------------------- GitHub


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
    base: str  # the merge base, so the report covers only what the PR changed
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


def post_comment(pr: PullRequest, body_path: Path) -> str:
    """Update this user's earlier report comment on the PR, or create one. Returns its URL."""
    me = gh("api", "user", "--jq", ".login").strip()
    ids = gh(
        "api",
        f"repos/{pr.repo}/issues/{pr.number}/comments",
        "--paginate",
        "--jq",
        f'.[] | select(.user.login == "{me}" and (.body | startswith("{MARKER}"))) | .id',
    ).split()
    if ids:
        return gh(
            "api",
            "-X",
            "PATCH",
            f"repos/{pr.repo}/issues/comments/{ids[-1]}",
            "-F",
            f"body=@{body_path}",
            "--jq",
            ".html_url",
        ).strip()
    return gh(
        "pr", "comment", str(pr.number), "--repo", pr.repo, "--body-file", str(body_path)
    ).strip()


# --------------------------------------------------------------------------- matching


def word_count(text: str) -> int:
    """Words the scorer will see: code blocks and markup are gone, inline code is one word."""
    return len(re.findall(r"[A-Za-z]+", prepare(text)))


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


# --------------------------------------------------------------------------- scoring


@dataclass
class Scored:
    words: int
    difficulty: float
    flags: list[Flag]


class Batch:
    """Parse every text first, then ask the decider about all of them at once.

    `strands-decider ask` loads the model on every call, so one call for the whole PR is much
    faster than one per block.
    """

    def __init__(self, nlp) -> None:
        self.nlp = nlp
        self.jobs: list[tuple[Counts, list[Candidate]]] = []

    def add(self, text: str) -> int:
        doc = self.nlp(prepare(text))
        self.jobs.append((measure(doc, None), candidates(doc, ask_inanimate=False)))
        return len(self.jobs) - 1

    def run(self, decider: Decider | None) -> None:
        if decider is None:
            return
        found = [c for _, cs in self.jobs for c in cs]
        print(f"asking the decider {len(found)} questions", file=sys.stderr)
        scores = iter(decider.judge(found) if found else [])
        for counts, cs in self.jobs:
            apply_answers(counts, cs, [next(scores) for _ in cs])

    def scored(self, job: int) -> Scored:
        counts = self.jobs[job][0]
        return Scored(counts.words, report(counts, WEIGHTS)["overall_difficulty"], counts.flags)


def original(text: str, source: str) -> str:
    """`text` as written in `source`, with the inline code the scorer replaced put back."""
    words = text.split()
    if not words:
        return text
    parts = []
    for w in words:
        m = re.fullmatch(r"(\W*)code(\W*)", w)
        if m:  # the placeholder, maybe with punctuation around it: "code;", "(code)"
            parts.append(re.escape(m[1]) + r"(?:`+[^`\n]+`+|code)" + re.escape(m[2]))
        else:
            parts.append(re.escape(w))
    m = re.search(r"\s+".join(parts), source)
    return " ".join(m.group(0).split()) if m else text


def _minor(flag: Flag) -> bool:
    if flag.kind != "long_dependency":
        return False
    return int(flag.detail.split()[0]) < MIN_LONG_ARCS


@dataclass
class Item:
    path: str
    name: str
    kind: str  # "docstring", "comment" or "section"
    line: int
    url: str
    status: str  # "added" or "changed"
    words: int
    before: float | None  # None when added, or when the old version was too short to score
    after: float
    new_flags: list[dict[str, str]] = field(default_factory=list)

    @property
    def change(self) -> float | None:
        return None if self.before is None else round(self.after - self.before, 2)


def review(
    nlp, decider: Decider | None, pr: PullRequest, min_words: int = MIN_WORDS
) -> dict[str, Any]:
    batch = Batch(nlp)
    # (path, new block, job for new, old block, job for old or None)
    pending: list[tuple[str, Block, int, Block | None, int | None]] = []
    skipped: list[str] = []
    short = 0
    old_all: list[str] = []
    new_all: list[str] = []
    for path, status, previous in changed_files(pr):
        if status == "removed":
            continue
        try:
            new = extractors.extract(path, file_at(pr.repo, path, pr.head))
            old = (
                []
                if status == "added"
                else extractors.extract(previous, file_at(pr.repo, previous, pr.base))
            )
        except ExtractError as exc:
            skipped.append(f"`{path}`: {exc}")
            continue
        for block, before in pair_blocks(old, new):
            if word_count(block.text) < min_words:
                short += 1
                continue
            if before is not None and word_count(before.text) < min_words:
                before_job = None  # too short to compare against
            else:
                before_job = batch.add(before.text) if before is not None else None
            pending.append((path, block, batch.add(block.text), before, before_job))
            new_all.append(block.text)
            if before_job is not None and before is not None:
                old_all.append(before.text)
    # The description has no earlier version to compare with, and it is left out of the
    # all-blocks score so that score still compares like with like.
    for block in markdown_sections.extract(pr.body):
        if word_count(block.text) < min_words:
            short += 1
            continue
        pending.append((DESCRIPTION, block, batch.add(block.text), None, None))
    description_job = batch.add(pr.body) if word_count(pr.body) >= min_words else None
    old_job = batch.add("\n\n".join(old_all)) if old_all else None
    new_job = batch.add("\n\n".join(new_all)) if new_all else None
    batch.run(decider)

    items: list[Item] = []
    for path, block, after_job, old_block, before_job in pending:
        after = batch.scored(after_job)
        before = batch.scored(before_job) if before_job is not None else None
        seen = {(f.kind, f.sentence) for f in before.flags} if before else set()
        flags = [
            {
                "kind": f.kind,
                "sentence": original(f.sentence, block.text),
                "detail": original(f.detail, original(f.sentence, block.text)),
            }
            for f in after.flags
            if (f.kind, f.sentence) not in seen and not _minor(f)
        ]
        items.append(
            Item(
                path=path,
                name=block.key,
                kind=block.kind,
                line=block.line,
                url=(
                    pr.url
                    if path == DESCRIPTION
                    else f"https://github.com/{pr.repo}/blob/{pr.head}/{path}#L{block.line}"
                ),
                status="changed" if old_block is not None else "added",
                words=after.words,
                before=before.difficulty if before else None,
                after=after.difficulty,
                new_flags=flags,
            )
        )

    overall = {
        "before": batch.scored(old_job).difficulty if old_job is not None else None,
        "after": batch.scored(new_job).difficulty if new_job is not None else None,
        "description": (
            batch.scored(description_job).difficulty if description_job is not None else None
        ),
    }
    return {
        "pr": {k: v for k, v in asdict(pr).items() if k != "body"},
        "decider": decider is not None,
        "min_words": min_words,
        "overall": overall,
        "items": [{**asdict(i), "change": i.change} for i in items],
        "short": short,
        "skipped": skipped,
    }


# --------------------------------------------------------------------------- report


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _before(i: dict[str, Any]) -> str:
    if i["before"] is not None:
        return _num(i["before"])
    return "new" if i["status"] == "added" else "short"


def render(data: dict[str, Any]) -> str:
    pr = data["pr"]
    items = data["items"]
    files = len({i["path"] for i in items})
    lines = [
        MARKER,
        "## Readability of changed docs and comments",
        "",
        f"[#{pr['number']}]({pr['url']}) · `{pr['base'][:7]}` → `{pr['head'][:7]}` · "
        f"{len(items)} blocks of {data['min_words']}+ words added or changed in {files} files",
        "",
    ]
    if not items:
        lines.append(f"No docs or comments of {data['min_words']}+ words were added or changed.")
    else:
        o = data["overall"]
        change = (
            ""
            if o["before"] is None or o["after"] is None
            else f" ({o['after'] - o['before']:+.1f})"
        )
        lines += [
            f"**All changed blocks in files together:** {_num(o['before'])} → "
            f"{_num(o['after'])}{change}. Difficulty is 0-10, and higher is harder.",
            "",
        ]
        if o.get("description") is not None:
            lines += [f"**PR description:** {_num(o['description'])}.", ""]
        lines += [
            "| File | Block | Before | After | Change |",
            "| --- | --- | --- | --- | --- |",
        ]

        def order(i: dict[str, Any]) -> tuple[float, float]:
            return (-(i["change"] or 0.0), -i["after"])  # largest increase, then hardest

        ranked = sorted(items, key=order)
        for i in ranked:
            change = "" if i["change"] is None else f"{i['change']:+.1f}"
            name = i["name"].replace("|", "\\|").replace("`", "")
            lines.append(
                f"| `{i['path']}` | [{i['kind']}: {name}]({i['url']}) | {_before(i)} | "
                f"{_num(i['after'])} | {change} |"
            )
        lines.append("")

        flagged = [i for i in ranked if i["new_flags"]]
        if flagged:
            lines += ["### Sentences flagged in this PR", ""]
        for i in flagged:
            where = i["path"] if i["path"] == DESCRIPTION else f"{i['path']}:{i['line']}"
            lines += [f"**[`{where}`]({i['url']})** · {i['kind']}: {i['name']}", ""]
            by_sentence: dict[str, list[str]] = {}
            for f in i["new_flags"]:
                label = KIND_LABELS.get(f["kind"], f["kind"]).lower()
                by_sentence.setdefault(f["sentence"], []).append(f"{label}: {f['detail']}")
            for sentence, reasons in by_sentence.items():
                lines += [f"- {sentence}", f"  <sub>{'; '.join(reasons)}</sub>"]
            lines.append("")
    if data["skipped"]:
        lines += ["", "Not read:", *[f"- {s}" for s in data["skipped"]]]
    checks = "all checks" if data["decider"] else "parse-based checks only, no decider"
    lines += [
        "",
        f"<sub>Advisory. Scored by `examples/complexity_measures/review_pr.py` ({checks}). "
        f"{data['short']} changed blocks under {data['min_words']} words were not checked.</sub>",
    ]
    body = "\n".join(lines)
    if len(body) > COMMENT_LIMIT:
        body = body[:COMMENT_LIMIT] + "\n\n… cut to fit a GitHub comment. See report.json."
    return body


# --------------------------------------------------------------------------- cli


def pick_decider(args: argparse.Namespace) -> Decider | None:
    if args.no_decider:
        return None
    if args.decider_url:
        return HttpDecider(args.decider_url)
    return AskDecider(args.model, args.device)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("pr", help="PR URL, or PR number with --repo")
    parser.add_argument("--repo", help="OWNER/REPO, when PR is a number (default: this repo)")
    parser.add_argument("--out", type=Path, default=Path("readability-report"))
    parser.add_argument("--post", action="store_true", help="create or update the PR comment")
    parser.add_argument(
        "--min-words",
        type=int,
        default=MIN_WORDS,
        help=f"skip blocks shorter than this (default {MIN_WORDS})",
    )
    parser.add_argument(
        "--no-decider", action="store_true", help="skip the decider check (no model needed)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="decider model for `ask`")
    parser.add_argument("--device", help="passed to `strands-decider ask --device`")
    parser.add_argument(
        "--decider-url", help="use a running `strands-decider serve` here instead of `ask`"
    )
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    args = parser.parse_args(argv)

    repo, number = parse_target(args.pr, args.repo)
    pr = load_pr(repo, number)
    data = review(load_nlp(args.spacy_model), pick_decider(args), pr, args.min_words)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(data, indent=2) + "\n")
    body_path = args.out / "report.md"
    body_path.write_text(render(data) + "\n")
    print(f"wrote {body_path} and {args.out / 'report.json'}")

    if args.post:
        print(f"posted {post_comment(pr, body_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
