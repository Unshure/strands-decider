"""Do the scores agree with docs writers' own readability edits?

Writers sometimes rewrite a docs section to make it read better and say so in the commit message
("improve readability", "simplify the wording", "reword"). Each such edit is a pair whose second
version its author judged easier to read. `collect` finds them in four docs repositories that
neither docs baseline nor its n-gram reference uses, in commits before 30 November 2022, and
`score` reports how often each score calls the edited section easier.

    python examples/complexity_measures/eval/docs_rewrites.py collect
    python examples/complexity_measures/eval/docs_rewrites.py score --no-decider \\
        --baseline skills/deslopping-text/scripts/baselines/docs.json

`collect` needs the `gh` CLI, logged in. The pairs go to a local `docs_rewrites/pairs.jsonl`,
which git ignores. A commit message is a weak label: some "readability" edits only fix a typo,
and some change the code examples. Sections whose prose changed by fewer than `MIN_CHANGED`
words are left out, and every other pair is counted as the author's call.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "docs_rewrites"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "skills" / "deslopping-text" / "scripts"))

from docs_corpus import clean  # noqa: E402
from extractors import markdown_sections  # noqa: E402
from human_vs_ai import win_rate  # noqa: E402
from measure import (  # noqa: E402
    BASELINE,
    DEFAULT_MODEL,
    DIFFICULTY_RATES,
    HttpDecider,
    load_baseline,
    load_ngrams,
    load_nlp,
    measure,
    parse,
    prepare,
    report,
    warn_if_parser_differs,
)

REPOS = {
    "nodejs/node": ("doc/", "MIT"),
    "mdn/content": ("files/en-us/", "CC-BY-SA-2.5"),
    "dotnet/docs": ("docs/", "CC-BY-4.0"),
    "MicrosoftDocs/azure-docs": ("articles/", "CC-BY-4.0"),
}
"""Each repository's docs folder and the license of its docs."""

KEYWORDS = ("readability", "simplify", "reword", "rephrase", "concise", "wordy", "clarity")
"""Search terms. GitHub matches them anywhere in a message, stems included ("readable")."""

REWRITE = re.compile(
    r"readability|more readable|easier to (?:read|understand)|simplif|reword|rephras|concise"
    r"|wordy|wordiness|clarity",
    re.IGNORECASE,
)
"""What a commit's subject line must say for its edit to count as a readability rewrite."""
BEFORE = "2022-11-30"
MAX_COMMITS = 150
"""Commits kept per repository, newest first, so no repository swamps the others."""

MAX_FILES = 5
"""Commits that change more markdown files than this are sweeps, not rewrites, and are skipped."""

MIN_WORDS = 80
MIN_CHANGED = 5


def gh(path: str, **params: str) -> Any:
    args = ["gh", "api", "-X", "GET", path]
    for key, value in params.items():
        args += ["-f", f"{key}={value}"]
    return json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)


def raw(repo: str, sha: str, path: str) -> str:
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        text: str = response.read().decode("utf-8", errors="replace")
        return text


def changed_words(before: str, after: str) -> tuple[int, int]:
    """Words the edit changed in the prose, and the shorter version's length."""
    a, b = prepare(before).split(), prepare(after).split()
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")
    return changed, min(len(a), len(b))


def section_pairs(before: str, after: str) -> list[dict[str, Any]]:
    """The sections an edit rewrote: same heading path, at least `MIN_WORDS` words on both
    sides, and between `MIN_CHANGED` words and half of the section changed. Most changed first.
    """
    old = {b.key: b.text for b in markdown_sections.extract(clean(before))}
    new = {b.key: b.text for b in markdown_sections.extract(clean(after))}
    pairs = []
    for key in old.keys() & new.keys():
        changed, length = changed_words(old[key], new[key])
        if length >= MIN_WORDS and MIN_CHANGED <= changed <= length / 2:
            pairs.append(
                {"section": key, "before": old[key], "after": new[key], "changed": changed}
            )
    return sorted(pairs, key=lambda p: (-p["changed"], p["section"]))


def commits(repo: str) -> list[dict[str, str]]:
    """Commits before `BEFORE` whose message names a readability edit, newest first."""
    found: dict[str, dict[str, str]] = {}
    for keyword in KEYWORDS:
        for page in (1, 2, 3):
            result = gh(
                "search/commits",
                q=f"repo:{repo} {keyword} committer-date:<{BEFORE}",
                sort="committer-date",
                per_page="100",
                page=str(page),
            )
            time.sleep(2.1)  # the search API allows 30 requests a minute
            for item in result["items"]:
                message = item["commit"]["message"].split("\n")[0]
                if not REWRITE.search(message):
                    continue
                if repo == "nodejs/node" and not message.lower().startswith("doc"):
                    continue  # node's commit subjects name the subsystem; keep the doc ones
                found[item["sha"]] = {
                    "sha": item["sha"],
                    "date": item["commit"]["committer"]["date"],
                    "message": message,
                }
            if len(result["items"]) < 100:
                break
    return sorted(found.values(), key=lambda c: c["date"], reverse=True)[:MAX_COMMITS]


def collect() -> int:
    DATA.mkdir(exist_ok=True)
    out = DATA / "pairs.jsonl"
    with out.open("w") as f:
        for repo, (folder, license_) in REPOS.items():
            kept = 0
            for commit in commits(repo):
                info = gh(f"repos/{repo}/commits/{commit['sha']}")
                files = [
                    x["filename"]
                    for x in info["files"]
                    if x["status"] == "modified"
                    and x["filename"].startswith(folder)
                    and x["filename"].endswith(".md")
                ]
                if not files or len(files) > MAX_FILES or not info["parents"]:
                    continue
                parent = info["parents"][0]["sha"]
                found = [
                    {"repo": repo, "license": license_, **commit, "path": path, **pair}
                    for path in files
                    for pair in section_pairs(
                        raw(repo, parent, path), raw(repo, commit["sha"], path)
                    )
                ]
                for pair in sorted(found, key=lambda p: (-p["changed"], p["path"]))[:2]:
                    f.write(json.dumps(pair) + "\n")
                    kept += 1
            print(f"{repo:<26} {kept:>4} pairs", flush=True)
    print(f"wrote {out}")
    return 0


def scores(result: dict[str, Any]) -> dict[str, float]:
    """The summary scores and every feature rate of one report; higher is harder for each."""
    out = {
        "overall_difficulty": result["overall_difficulty"],
        "relative_difficulty": result["relative_difficulty"],
        "100 - flesch_reading_ease": 100 - result["flesch_reading_ease"],
        "reading_load_per_100_words": result["reading_load_per_100_words"],
    }
    out.update({name: result["rates"].get(name) for name in DIFFICULTY_RATES})
    return {k: v for k, v in out.items() if v is not None}


def easier_share(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Share of `(before, after)` pairs where the after side scores lower, ties as half, with
    the two-sided sign-test p-value over the untied pairs."""
    result = win_rate(pairs)
    return {
        "rate": result["rate"],
        "easier": result["ai_higher"],  # win_rate counts the first value being higher
        "harder": result["human_higher"],
        "ties": result["ties"],
        "sign_test_p": result["sign_test_p"],
    }


def score(args: argparse.Namespace) -> int:
    nlp = load_nlp(args.spacy_model)
    baseline = load_baseline(args.baseline)
    warn_if_parser_differs(args.spacy_model, baseline)
    decider = None if args.no_decider else HttpDecider(model=args.model)
    ngrams = load_ngrams(baseline, args.baseline)
    noun_lemmas = frozenset(baseline["noun_lemmas"].split())

    def scored(text: str) -> dict[str, float]:
        counts = measure(parse(nlp, text), decider, noun_lemmas=noun_lemmas, ngrams=ngrams)
        return scores(report(counts, baseline))

    rows = []
    for line in (DATA / "pairs.jsonl").read_text().splitlines():
        pair = json.loads(line)
        rows.append(
            {"repo": pair["repo"], "before": scored(pair["before"]), "after": scored(pair["after"])}
        )

    summary: dict[str, Any] = {}
    for group in ["all", *REPOS]:
        chosen = [r for r in rows if group in ("all", r["repo"])]
        summary[group] = {
            name: easier_share(
                [(r["before"][name], r["after"][name]) for r in chosen if name in r["after"]]
            )
            for name in rows[0]["after"]
        }
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(f"share of {len(rows)} rewrites each score calls easier (ties count half; sign test p):")
    for name in summary["all"]:
        cells = "  ".join(
            f"{group.split('/')[0]} {summary[group][name]['rate']:.2f}"
            for group in REPOS
            if summary[group][name]["rate"] is not None
        )
        overall = summary["all"][name]
        print(f"  {name:<52} {overall['rate']:.2f} (p={overall['sign_test_p']:.3f})  {cells}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect", help="find the rewrites on GitHub (needs gh)")
    run = sub.add_parser("score", help="score both sides of every rewrite")
    run.add_argument("--baseline", type=Path, default=BASELINE, help="human baseline JSON")
    run.add_argument("--spacy-model", default="en_core_web_sm")
    run.add_argument("--no-decider", action="store_true", help="skip the two decider features")
    run.add_argument(
        "--model", default=DEFAULT_MODEL, help="the model the decider server answers with"
    )
    run.add_argument("--out", type=Path, help="also write every pair's scores to this file")
    args = parser.parse_args(argv)
    return collect() if args.command == "collect" else score(args)


if __name__ == "__main__":
    sys.exit(main())
