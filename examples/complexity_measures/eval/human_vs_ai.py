"""Does the scorer find AI-written text harder to read than human text on the same topic?

The texts live in a local `human_vs_ai/` folder that git ignores. `topics.jsonl` lists the
topics. For each, `human/<slug>.txt` is the lead section of the Wikipedia article as of its
last revision before 2020, and `ai/<model>/<slug>.txt` is an encyclopedia-style lead of the
same length written by that model. The script scores every text with
`skills/deslopping-text/scripts/measure.py` and reports, for `relative_difficulty` and for
each feature, where higher is harder to read:

- `paired`: how often the AI text scores higher than the human text on the same topic, ties
  counted as half, with a two-sided sign test;
- `auc`: how often an AI text scores higher than a human text on any topic, the chance that
  the score ranks a random AI text above a random human one.

    python examples/complexity_measures/eval/human_vs_ai.py            # needs a decider server
    python examples/complexity_measures/eval/human_vs_ai.py --no-decider --out results.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import spacy

HERE = Path(__file__).resolve().parent
DATA = HERE / "human_vs_ai"
sys.path.insert(0, str(HERE.parents[2] / "skills" / "deslopping-text" / "scripts"))

from measure import (  # noqa: E402
    DEFAULT_MODEL,
    DIFFICULTY_RATES,
    SPACY_MODEL,
    HttpDecider,
    load_baseline,
    load_ngrams,
    measure,
    parse,
    report,
    warn_if_parser_differs,
)


def win_rate(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Share of `(ai, human)` pairs where the AI value is higher, ties as half, with the
    two-sided sign-test p-value over the untied pairs."""
    wins = sum(a > h for a, h in pairs)
    losses = sum(a < h for a, h in pairs)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n if n else 1.0
    return {
        "rate": round((wins + (len(pairs) - n) / 2) / len(pairs), 3) if pairs else None,
        "ai_higher": wins,
        "human_higher": losses,
        "ties": len(pairs) - n,
        "sign_test_p": round(min(1.0, 2 * tail), 4),
    }


def auc(ai: Sequence[float], human: Sequence[float]) -> float | None:
    """Chance that a random AI value beats a random human value, ties as half."""
    if not ai or not human:
        return None
    wins = sum((a > h) + 0.5 * (a == h) for a in ai for h in human)
    return round(wins / (len(ai) * len(human)), 3)


def difficulty_scores(result: dict[str, Any]) -> dict[str, float]:
    """`relative_difficulty` and every rate in `DIFFICULTY_RATES` the text has."""
    out = {"relative_difficulty": result["relative_difficulty"]}
    out.update({name: result["rates"].get(name) for name in DIFFICULTY_RATES})
    return {k: v for k, v in out.items() if v is not None}


def summarize(scores: dict[tuple[str, str], dict[str, float]], models: list[str]) -> dict:
    topics = sorted({t for _, t in scores})
    measures = ["relative_difficulty", *DIFFICULTY_RATES]
    table: dict[str, Any] = {}
    for name in measures:
        row: dict[str, Any] = {}
        for group in ["all", *models]:
            chosen = models if group == "all" else [group]
            pairs = [
                (scores[(m, t)][name], scores[("human", t)][name])
                for m in chosen
                for t in topics
                if name in scores.get((m, t), {}) and name in scores.get(("human", t), {})
            ]
            if not pairs:
                continue
            row[group] = {
                "paired": win_rate(pairs),
                "auc": auc([a for a, _ in pairs], [h for _, h in pairs]),
            }
        if row:
            table[name] = row
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument("--no-decider", action="store_true", help="skip the two decider features")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="the model the decider server answers with"
    )
    parser.add_argument("--out", type=Path, help="also write every text's report to this file")
    args = parser.parse_args(argv)

    nlp = spacy.load(args.spacy_model)
    baseline = load_baseline()
    warn_if_parser_differs(args.spacy_model, baseline)
    decider = None if args.no_decider else HttpDecider(model=args.model)
    ngrams = load_ngrams(baseline)
    noun_lemmas = frozenset(baseline["noun_lemmas"].split())

    topics = [json.loads(line) for line in (DATA / "topics.jsonl").read_text().splitlines() if line]
    models = sorted(p.name for p in (DATA / "ai").iterdir() if p.is_dir())
    reports: dict[str, dict[str, Any]] = {}
    scores: dict[tuple[str, str], dict[str, float]] = {}
    for topic in topics:
        for source in ["human", *models]:
            folder = DATA / "human" if source == "human" else DATA / "ai" / source
            path = folder / f"{topic['slug']}.txt"
            if not path.exists():
                continue
            counts = measure(
                parse(nlp, path.read_text()), decider, noun_lemmas=noun_lemmas, ngrams=ngrams
            )
            result = report(counts, baseline)
            reports[f"{source}/{topic['slug']}"] = result
            scores[(source, topic["slug"])] = difficulty_scores(result)
            print(f"{source:>18} {topic['slug']:<24} {result['relative_difficulty']}", flush=True)

    summary = summarize(scores, models)
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "reports": reports}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print("\nshare of pairs where the AI text scores harder to read (paired / auc):")
    for name, row in summary.items():
        cells = "  ".join(
            f"{group} {cell['paired']['rate']:.2f}/{cell['auc']:.2f}" for group, cell in row.items()
        )
        print(f"  {name:<52} {cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
