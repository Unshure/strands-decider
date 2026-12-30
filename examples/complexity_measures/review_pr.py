"""Score the docstrings a GitHub pull request adds or changes, and report them.

**Experimental.** Advisory only: the report never fails anything.

For each Python file the PR touches, the old and new docstrings of the module, its classes and
its functions are matched by qualified name. Added and changed ones are scored with `measure`.
The report lists each one's difficulty before and after (0-10, higher is harder), and the
sentences flagged in the new version that were not flagged in the old one.

    python examples/complexity_measures/review_pr.py https://github.com/OWNER/REPO/pull/123
    python examples/complexity_measures/review_pr.py 123 --repo OWNER/REPO --post

It writes `report.md` and `report.json` to `--out`. In a GitHub workflow, upload that folder
with `actions/upload-artifact`. `--post` creates the PR comment, or updates the one it made
before. It reads the PR and posts with the `gh` CLI, so it uses your `gh auth`.

The noun-used-as-a-verb check runs the decider with `strands-decider ask`, so no server is
needed. Every question in the PR goes into one `ask` call, because each call loads the model.
`--no-decider` skips it and runs only the parse-based checks. `--decider-url` uses a running
`strands-decider serve` instead. The inanimate-subject check never runs here: in docstrings,
"Returns the..." is normal.
"""

from __future__ import annotations

import argparse
import ast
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

MARKER = "<!-- complexity-measures:docstring-report -->"
"""The first line of the PR comment, so a later run finds and updates it."""

MIN_WORDS = 40
"""A docstring shorter than this gets flags but no score: scores are noise on short text."""

MIN_LONG_ARCS = 5
"""A sentence is flagged for long-range dependencies at this many far-from-head words.

`measure` flags at 3, which is noisy on the short sentences docstrings have. The count still
goes into the score either way.
"""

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
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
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
    return PullRequest(repo, number, info["html_url"], base, head)


def changed_python_files(pr: PullRequest) -> list[tuple[str, str, str]]:
    """`(path, status, previous_path)` for every `.py` file in the PR."""
    out = gh(
        "api",
        f"repos/{pr.repo}/pulls/{pr.number}/files",
        "--paginate",
        "--jq",
        ".[] | [.filename, .status, (.previous_filename // .filename)] | @tsv",
    )
    files = [tuple(line.split("\t")) for line in out.splitlines() if line]
    return [f for f in files if f[0].endswith(".py")]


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


# --------------------------------------------------------------------------- docstrings


def docstrings(source: str) -> dict[str, str]:
    """Every docstring in `source`, keyed by qualified name (`<module>`, `Class.method`)."""
    tree = ast.parse(source)
    found: dict[str, str] = {}
    if doc := ast.get_docstring(tree):
        found["<module>"] = doc

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if doc := ast.get_docstring(child):
                    found[name] = doc
                visit(child, name + ".")
            else:
                visit(child, prefix)  # defs under `if`, `try` and the like

    visit(tree, "")
    return found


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


# --------------------------------------------------------------------------- scoring


@dataclass
class Scored:
    words: int
    difficulty: float
    flags: list[Flag]


class Batch:
    """Parse every text first, then ask the decider about all of them at once.

    `strands-decider ask` loads the model on every call, so one call for the whole PR is much
    faster than one per docstring.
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
    status: str  # "added" or "changed"
    words: int
    before: float | None
    after: float
    new_flags: list[dict[str, str]] = field(default_factory=list)

    @property
    def change(self) -> float | None:
        return None if self.before is None else round(self.after - self.before, 2)


def review(nlp, decider: Decider | None, pr: PullRequest) -> dict[str, Any]:
    batch = Batch(nlp)
    # (path, name, new docstring, job for new, job for old or None)
    pending: list[tuple[str, str, str, int, int | None]] = []
    skipped: list[str] = []
    old_all: list[str] = []
    new_all: list[str] = []
    for path, status, previous in changed_python_files(pr):
        if status == "removed":
            continue
        try:
            new = docstrings(file_at(pr.repo, path, pr.head))
            old = {} if status == "added" else docstrings(file_at(pr.repo, previous, pr.base))
        except SyntaxError as exc:
            skipped.append(f"`{path}`: does not parse ({exc.msg}, line {exc.lineno})")
            continue
        for name, doc in new.items():
            if old.get(name) == doc:
                continue
            after = batch.add(docstring_text(doc))
            before = batch.add(docstring_text(old[name])) if name in old else None
            pending.append((path, name, doc, after, before))
            new_all.append(docstring_text(doc))
            if name in old:
                old_all.append(docstring_text(old[name]))
    old_job = batch.add("\n\n".join(old_all)) if old_all else None
    new_job = batch.add("\n\n".join(new_all)) if new_all else None
    batch.run(decider)

    items: list[Item] = []
    for path, name, doc, after_job, before_job in pending:
        after = batch.scored(after_job)
        before = batch.scored(before_job) if before_job is not None else None
        seen = {(f.kind, f.sentence) for f in before.flags} if before else set()
        flags = [
            {
                "kind": f.kind,
                "sentence": original(f.sentence, doc),
                "detail": original(f.detail, original(f.sentence, doc)),
            }
            for f in after.flags
            if (f.kind, f.sentence) not in seen and not _minor(f)
        ]
        items.append(
            Item(
                path,
                name,
                "changed" if before else "added",
                after.words,
                before.difficulty if before else None,
                after.difficulty,
                flags,
            )
        )

    overall = {
        "before": batch.scored(old_job).difficulty if old_job is not None else None,
        "after": batch.scored(new_job).difficulty if new_job is not None else None,
    }
    return {
        "pr": asdict(pr),
        "decider": decider is not None,
        "overall": overall,
        "items": [{**asdict(i), "change": i.change} for i in items],
        "skipped": skipped,
    }


# --------------------------------------------------------------------------- report


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def render(data: dict[str, Any]) -> str:
    pr = data["pr"]
    items = data["items"]
    files = len({i["path"] for i in items})
    lines = [
        MARKER,
        "## Docstring readability",
        "",
        f"[#{pr['number']}]({pr['url']}) · `{pr['base'][:7]}` → `{pr['head'][:7]}` · "
        f"{len(items)} docstrings added or changed in {files} files",
        "",
    ]
    if not items:
        lines.append("No docstrings were added or changed.")
    else:
        o = data["overall"]
        change = (
            ""
            if o["before"] is None or o["after"] is None
            else f" ({o['after'] - o['before']:+.1f})"
        )
        lines += [
            f"**All changed docstrings together:** {_num(o['before'])} → {_num(o['after'])}"
            f"{change}. Difficulty is 0-10, and higher is harder.",
            "",
        ]

        def order(i: dict[str, Any]) -> tuple[bool, float, float]:
            # Scored before short, then the largest increase, then the hardest.
            return (i["words"] < MIN_WORDS, -(i["change"] or 0.0), -i["after"])

        scored = [i for i in sorted(items, key=order) if i["words"] >= MIN_WORDS]
        short = len(items) - len(scored)
        if scored:
            lines += [
                "| File | Object | Before | After | Change |",
                "| --- | --- | --- | --- | --- |",
            ]
            for i in scored:
                before = "new" if i["before"] is None else _num(i["before"])
                change = "" if i["change"] is None else f"{i['change']:+.1f}"
                lines.append(
                    f"| `{i['path']}` | `{i['name']}` | {before} | {_num(i['after'])} | {change} |"
                )
            lines.append("")
        if short:
            lines += [
                f"{short} more docstrings are under {MIN_WORDS} words, so they are checked for "
                "flags but not scored.",
                "",
            ]

        flagged = [i for i in sorted(items, key=order) if i["new_flags"]]
        if flagged:
            lines += ["### Sentences flagged in this PR", ""]
        for i in flagged:
            lines += [f"**`{i['path']}` · `{i['name']}`**", ""]
            by_sentence: dict[str, list[str]] = {}
            for f in i["new_flags"]:
                label = KIND_LABELS.get(f["kind"], f["kind"]).lower()
                by_sentence.setdefault(f["sentence"], []).append(f"{label}: {f['detail']}")
            for sentence, reasons in by_sentence.items():
                lines += [f"- {sentence}", f"  <sub>{'; '.join(reasons)}</sub>"]
            lines.append("")
    if data["skipped"]:
        lines += ["", "Not scored:", *[f"- {s}" for s in data["skipped"]]]
    checks = "all checks" if data["decider"] else "parse-based checks only, no decider"
    lines += [
        "",
        f"<sub>Advisory. Scored by `examples/complexity_measures/review_pr.py` ({checks}). "
        f"Docstrings under {MIN_WORDS} words get flags but no score.</sub>",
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
    parser.add_argument("--out", type=Path, default=Path("docstring-report"))
    parser.add_argument("--post", action="store_true", help="create or update the PR comment")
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
    data = review(load_nlp(args.spacy_model), pick_decider(args), pr)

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
