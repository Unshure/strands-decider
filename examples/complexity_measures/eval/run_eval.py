"""Evaluate `measure.py` against a labelled set of before/after pairs.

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

import spacy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from measure import (  # noqa: E402
    HttpDecider,
    measure,
    report,
    strip_fenced_code,
    strip_inline_code,
)

SAME_TOLERANCE = 0.15
"""`overall_difficulty` points. Scores closer than this count as a `same` verdict.

`overall_difficulty` lives on a 0-10 scale, so 0.15 is ~1.5 % of range — tight enough to
register the hand-rewrite gap in the vllm-inference-flow pair (0.27 points) without
flipping on round-off.
"""


def predict(score_a: float, score_b: float) -> str:
    if abs(score_a - score_b) < SAME_TOLERANCE:
        return "same"
    return "a" if score_a > score_b else "b"


def score(nlp, decider: HttpDecider, path: Path) -> dict:
    doc = nlp(strip_inline_code(strip_fenced_code(path.read_text())))
    return report(measure(doc, decider))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.jsonl")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    args = parser.parse_args(argv)

    try:
        nlp = spacy.load(args.spacy_model)
    except OSError as exc:
        raise SystemExit(
            f"spaCy model '{args.spacy_model}' is not installed. Run:\n"
            f"    python -m spacy download {args.spacy_model}"
        ) from exc

    decider = HttpDecider()
    pairs = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]

    rows: list[dict] = []
    correct = 0
    for pair in pairs:
        a = score(nlp, decider, (HERE / pair["a"]).resolve())
        b = score(nlp, decider, (HERE / pair["b"]).resolve())
        guess = predict(a["overall_difficulty"], b["overall_difficulty"])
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
                "a_reading_load": a["reading_load"],
                "b_reading_load": b["reading_load"],
                "a_flesch": a["flesch_reading_ease"],
                "b_flesch": b["flesch_reading_ease"],
            }
        )

    print(
        json.dumps(
            {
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
