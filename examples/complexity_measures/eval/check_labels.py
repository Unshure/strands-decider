"""Recheck the current rules, decider questions and cutoffs against the hand labels.

`labels/` holds hand-labelled candidates for the two decider features and for object
relatives without a relativizer (what each file holds, in `labels/README.md`). The script
asks the current decider question about every labelled denominal verb and inanimate subject,
applies the current object-relative rule to every labelled clause, and prints how the result
agrees with the labels:

- **decider features:** the share of labelled-right candidates the decider says yes to
  (recall), the share of its yes answers that are right (precision, as a range: the low end
  counts candidates labelled unclear as wrong, the high end as right), and ROC AUC, how well
  its score ranks right candidates above wrong ones;
- **object relatives:** how many hits of each label the rule still counts.

Run it after changing a question, a cutoff, the decider model or the rule:

    strands-decider serve StrandsAgents/strands-decider-E4B-gemma4-v2-2611 --port 8099
    python examples/complexity_measures/eval/check_labels.py
    python examples/complexity_measures/eval/check_labels.py --no-decider   # rule only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels"
sys.path.insert(0, str(HERE.parents[2] / "skills" / "deslopping-text" / "scripts"))

from measure import (  # noqa: E402
    DENOMINAL_PRESENT,
    INANIMATE_PRESENT,
    SPACY_MODEL,
    Candidate,
    HttpDecider,
    denominal_question,
    inanimate_question,
    load_nlp,
    object_relative,
    parse,
)


def agreement(scores: Sequence[float], labels: Sequence[str], cutoff: float) -> dict[str, Any]:
    """Recall, precision range and ROC AUC of `scores` against `y` / `n` / `u` labels."""
    pairs = list(zip(scores, labels, strict=True))
    yes = [label for score, label in pairs if score >= cutoff]
    right, wrong, unclear = yes.count("y"), yes.count("n"), yes.count("u")
    pos = [score for score, label in pairs if label == "y"]
    neg = [score for score, label in pairs if label == "n"]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return {
        "labelled": dict(Counter(labels)),
        "yes": {"right": right, "unclear": unclear, "wrong": wrong},
        "recall": round(right / len(pos), 3) if pos else None,
        "precision": [round(right / len(yes), 3), round((right + unclear) / len(yes), 3)]
        if yes
        else None,
        "roc_auc": round(wins / (len(pos) * len(neg)), 3) if pos and neg else None,
    }


def _find(doc: Any, text: str, child: str | None = None) -> Any:
    """The token `text` (with a subject `child`, when given), preferring a verb."""
    matches = [t for t in doc if t.text == text]
    if child is not None:
        matches = [t for t in matches if any(c.text == child for c in t.children)] or matches
    return next((t for t in matches if t.pos_ == "VERB"), matches[0] if matches else None)


def decider_rows(nlp: Any, decider: HttpDecider, kind: str) -> dict[str, dict[str, Any]]:
    """Ask the current question about every labelled `kind` row, grouped by where it came from."""
    rows = [json.loads(line) for line in (LABELS / f"{kind}.jsonl").read_text().splitlines()]
    found: list[Candidate] = []
    kept: list[dict[str, Any]] = []
    for row in rows:
        doc = parse(nlp, row["sentence"])
        if kind == "denominal":
            verb = _find(doc, row["verb"])
            question = None if verb is None else denominal_question(verb)
        else:
            verb = _find(doc, row["verb"], child=row["subj"])
            subj = (
                None
                if verb is None
                else next((c for c in verb.children if c.text == row["subj"]), None)
            )
            question = None if subj is None else inanimate_question(verb, subj)
        if question is None:
            continue  # the parse no longer has the word; rare, and reported below
        found.append(Candidate(kind, verb.sent, question, row["verb"], row["sentence"]))
        kept.append(row)
    scores = decider.judge(found)
    cutoff = DENOMINAL_PRESENT if kind == "denominal" else INANIMATE_PRESENT
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(kept):
        first = row["source"].split(" ", 1)[0]
        group = {"lexicon-labelled": "lexicon-labelled uses", "prompt": "prompt comparison set"}
        groups.setdefault(group.get(first, "earlier decider hits"), []).append(i)
    result = {
        name: agreement([scores[i] for i in idx], [kept[i]["label"] for i in idx], cutoff)
        for name, idx in groups.items()
    }
    result["not found in the parse"] = {"rows": len(rows) - len(kept)}
    return result


def object_relative_rows(nlp: Any) -> dict[str, Any]:
    """How many labelled object-relative hits of each label the current rule still counts."""
    rows = [
        json.loads(line) for line in (LABELS / "object_relatives.jsonl").read_text().splitlines()
    ]
    counted: Counter[str] = Counter()
    for row in rows:
        doc = parse(nlp, row["sentence"])
        if any(
            t.dep_ == "relcl"
            and t.text == row["verb"]
            and t.head.text == row["head"]
            and object_relative(t) == "without"
            for t in doc
        ):
            counted[row["label"]] += 1
    return {"labelled": dict(Counter(r["label"] for r in rows)), "still_counted": dict(counted)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument("--decider-url", help="a running `strands-decider serve`")
    parser.add_argument("--no-decider", action="store_true", help="check the rule only")
    args = parser.parse_args(argv)

    nlp = load_nlp(args.spacy_model)
    report: dict[str, Any] = {"object_relatives_without_relativizer": object_relative_rows(nlp)}
    if not args.no_decider:
        decider = HttpDecider(args.decider_url)
        report["denominal_verbs"] = decider_rows(nlp, decider, "denominal")
        report["inanimate_subjects"] = decider_rows(nlp, decider, "inanimate")
    print(json.dumps(report, indent=1))
    print("\nsummary:")
    orc = report["object_relatives_without_relativizer"]
    print(f"  object relatives: still counted {orc['still_counted']} of {orc['labelled']}")
    for feature in ("denominal_verbs", "inanimate_subjects"):
        for group, r in report.get(feature, {}).items():
            if "labelled" in r:
                low, high = r["precision"] or (None, None)
                print(
                    f"  {feature} / {group} (n={sum(r['labelled'].values())}): recall "
                    f"{r['recall']}, precision {low}-{high}, ROC AUC {r['roc_auc']}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
