"""Build the human baseline that `measure.py` compares documents against.

With no arguments, the script downloads the test and validation splits of WikiText-103
(Wikipedia Good and Featured articles, released 2016, before LLM-written text) from the Hugging
Face Hub and scores every article. Pass your own files to build a baseline for another genre,
such as human-written design docs:

    python examples/complexity_measures/baseline.py                      # WikiText-103
    python examples/complexity_measures/baseline.py docs/*.md --name design-docs \\
        --out examples/complexity_measures/baselines/design-docs.json

The output holds the share of dependency arcs in each sentence-length bin (the weights the
paper standardizes dependency length with) and every document's rates, sorted, so
`measure.py` can place a new document in the human distribution. The decider features are
left out unless you pass `--decider`, which needs a running server and asks one request per
sentence of the corpus. WikiText needs `pyarrow`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import spacy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure import (
    BASELINE,
    DEP_LENGTH_BINS,
    MIN_WORDS,
    HttpDecider,
    measure,
    rates,
    strip_fenced_code,
    strip_inline_code,
)

WIKITEXT = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-103-raw-v1/{split}-00000-of-00001.parquet"
)

_TITLE = re.compile(r" = [^=].*[^=] = \n")
_HEADING = re.compile(r" (= )+.*( =)+ \n")
_DETOKENIZE = [
    (re.compile(r" @(.)@ "), r"\1"),  # "1 @,@ 000" -> "1,000", "well @-@ known" -> "well-known"
    (re.compile(r" ([.,;:!?)\]}]|'s|n't|'re|'ve|'ll|'d|'m)(?=\s)"), r"\1"),
    (re.compile(r"([(\[{]) "), r"\1"),
]


def wikitext_articles() -> list[str]:
    import io

    import pyarrow.parquet as pq

    articles: list[str] = []
    for split in ("test", "validation"):
        with urllib.request.urlopen(WIKITEXT.format(split=split), timeout=120) as response:
            lines = pq.read_table(io.BytesIO(response.read())).column("text").to_pylist()
        current: list[str] = []
        for line in lines:
            if _TITLE.fullmatch(line):
                if current:
                    articles.append("".join(current))
                current = []
            elif line.strip() and not _HEADING.fullmatch(line):
                for pattern, repl in _DETOKENIZE:
                    line = pattern.sub(repl, line)
                current.append(line.strip() + "\n")
        if current:
            articles.append("".join(current))
    return articles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("documents", nargs="*", type=Path, help="default: WikiText-103")
    parser.add_argument("--name", default="WikiText-103 test+validation (Wikipedia, 2016)")
    parser.add_argument("--out", type=Path, default=BASELINE)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--decider", action="store_true", help="also score the decider features")
    args = parser.parse_args(argv)

    if args.documents:
        texts = [strip_inline_code(strip_fenced_code(p.read_text())) for p in args.documents]
    else:
        texts = wikitext_articles()

    nlp = spacy.load(args.spacy_model)
    decider = HttpDecider() if args.decider else None
    counts = [
        c
        for c in (measure(doc, decider) for doc in nlp.pipe(texts, batch_size=8))
        if c.rate_words >= MIN_WORDS
    ]

    arcs = [sum(c.dep_bin_arcs[i] for c in counts) for i in range(len(DEP_LENGTH_BINS))]
    weights = [round(a / sum(arcs), 4) for a in arcs]
    per_doc = [rates(c, weights) for c in counts]
    features = {
        name: {"values": sorted(v for d in per_doc if (v := d[name]) is not None)}
        for name in per_doc[0]
        if any(d[name] is not None for d in per_doc)
    }

    baseline = {
        "corpus": {
            "name": args.name,
            "documents": len(counts),
            "words": sum(c.rate_words for c in counts),
            "sentences": sum(c.sentences for c in counts),
            "spacy_model": args.spacy_model,
            "decider_features": args.decider,
        },
        "dependency_length_bins": [list(b) for b in DEP_LENGTH_BINS],
        "dependency_length_bin_weights": weights,
        "features": features,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(baseline, indent=1) + "\n")
    print(json.dumps(baseline["corpus"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
