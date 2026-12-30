"""Evaluate `skills/deslopping-text/scripts/measure.py` against a labelled set of before/after pairs.

Each line of `dataset.jsonl` is one pair:

    {"id": "...", "a": "data/...", "b": "data/...", "harder": "a" | "b" | "same", "notes": "..."}

Paths are resolved relative to this file. The script runs `measure` on both documents
of every pair, compares the composite `overall_difficulty`, and reports how often the
model agrees with the label. Pairs labelled `same` require the two scores to differ
by less than `SAME_TOLERANCE`.

Start a decider server first (same shape as the main example):

    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8099
    python examples/complexity_measures/eval/run_eval.py

`STRANDS_DECIDER_URL` overrides the endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "skills" / "deslopping-text" / "scripts"))

from measure import (  # noqa: E402
    BASELINE,
    DEFAULT_MODEL,
    SPACY_MODEL,
    HttpDecider,
    NgramModel,
    load_baseline,
    load_ngrams,
    load_nlp,
    measure,
    parse,
    report,
    warn_if_parser_differs,
)

SAME_TOLERANCE = {"overall_difficulty": 0.15, "relative_difficulty": 0.1}
"""Scores closer than this count as a `same` verdict.

`overall_difficulty` lives on a 0-10 scale, so 0.15 is ~1.5 % of range — tight enough to
register the hand-rewrite gap in the vllm-inference-flow pair (0.27 points) without
flipping on round-off. `relative_difficulty` is in standard deviations of the human corpus.
"""


def predict(score_a: float, score_b: float, tolerance: float) -> str:
    if abs(score_a - score_b) < tolerance:
        return "same"
    return "a" if score_a > score_b else "b"


def score(
    nlp, decider: HttpDecider | None, ngrams: NgramModel | None, baseline: dict, path: Path
) -> dict:
    doc = parse(nlp, path.read_text())
    noun_lemmas = frozenset(baseline["noun_lemmas"].split())
    counts = measure(doc, decider, noun_lemmas=noun_lemmas, ngrams=ngrams)
    return report(counts, baseline)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    parser.add_argument("--score", choices=sorted(SAME_TOLERANCE), default="overall_difficulty")
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="human baseline JSON")
    parser.add_argument(
        "--no-decider", action="store_true", help="skip the two decider-judged features"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="the model the decider server answers with"
    )
    args = parser.parse_args(argv)

    nlp = load_nlp(args.spacy_model)
    baseline = load_baseline(args.baseline)
    warn_if_parser_differs(args.spacy_model, baseline)
    decider = None if args.no_decider else HttpDecider(model=args.model)
    ngrams = load_ngrams(baseline, args.baseline)
    pairs = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]

    rows: list[dict] = []
    correct = 0
    for pair in pairs:
        a = score(nlp, decider, ngrams, baseline, (HERE / pair["a"]).resolve())
        b = score(nlp, decider, ngrams, baseline, (HERE / pair["b"]).resolve())
        guess = predict(a[args.score], b[args.score], SAME_TOLERANCE[args.score])
        hit = guess == pair["harder"]
        correct += hit
        rows.append(
            {
                "id": pair["id"],
                "label_harder": pair["harder"],
                "predicted_harder": guess,
                "correct": hit,
                "a_overall": a["overall_difficulty"],
                "b_overall": b["overall_difficulty"],
                "a_relative_difficulty": a["relative_difficulty"],
                "b_relative_difficulty": b["relative_difficulty"],
                "a_reading_load": a["reading_load"],
                "b_reading_load": b["reading_load"],
                "a_flesch": a["flesch_reading_ease"],
                "b_flesch": b["flesch_reading_ease"],
            }
        )

    print(
        json.dumps(
            {
                "score": args.score,
                "decider": decider is not None,
                "pairs": len(pairs),
                "correct": correct,
                "accuracy": round(correct / max(len(pairs), 1), 3),
                "results": rows,
            },
            indent=2,
        )
    )
    return 0 if correct == len(pairs) else 1


if __name__ == "__main__":
    sys.exit(main())
