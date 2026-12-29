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
sentence of the corpus. After a change to the parse features only, `--decider-from` copies the
decider features from an earlier baseline of the same documents instead. WikiText needs
`pyarrow`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import spacy
from spacy.tokens import Doc

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure import (
    BASELINE,
    DEP_LENGTH_BINS,
    MIN_WORDS,
    SPACY_MODEL,
    HttpDecider,
    mark_placeholders,
    measure,
    rates,
    strip_fenced_code,
    strip_inline_code,
)

SAMPLE_SEED = 0
"""`--sample` always draws the same documents, so two prompt versions see the same text."""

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


def noun_dominant_lemmas(docs: list[Doc]) -> list[str]:
    """Lemmas the corpus uses more often as a noun than as a verb: the denominal prefilter."""
    nouns: Counter[str] = Counter()
    verbs: Counter[str] = Counter()
    for doc in docs:
        for t in doc:
            if t.lemma_.isalpha():
                if t.pos_ == "NOUN":
                    nouns[t.lemma_.lower()] += 1
                elif t.pos_ == "VERB":
                    verbs[t.lemma_.lower()] += 1
    return sorted(lemma for lemma, n in nouns.items() if n > verbs[lemma])


def earlier_features(path: Path, corpus: dict[str, Any], noun_lemmas: str) -> dict[str, Any]:
    """The feature columns of an earlier baseline, after checking it scored the same documents
    with the same parser and noun-lemma prefilter.

    Nothing here can tell whether the decider candidates or questions changed since that
    baseline was built, so rerun with `--decider` after such a change.
    """
    earlier = json.loads(path.read_text())
    if not earlier["corpus"].get("decider_features"):
        raise SystemExit(f"{path} has no decider features to copy")
    for key in ("documents", "sampled_from", "words", "sentences", "spacy_model"):
        if earlier["corpus"].get(key) != corpus[key]:
            raise SystemExit(
                f"{path} does not match this run: {key} is {earlier['corpus'].get(key)}, "
                f"not {corpus[key]}"
            )
    if earlier["noun_lemmas"] != noun_lemmas:
        raise SystemExit(f"{path} used another noun-lemma prefilter")
    features: dict[str, Any] = earlier["features"]
    return features


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("documents", nargs="*", type=Path, help="default: WikiText-103")
    parser.add_argument("--name", default="WikiText-103 test+validation (Wikipedia, 2016)")
    parser.add_argument("--out", type=Path, default=BASELINE)
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--decider", action="store_true", help="also score the decider features")
    source.add_argument(
        "--decider-from",
        type=Path,
        metavar="BASELINE",
        help="copy the decider features from an earlier baseline of the same documents, after a "
        "change to the parse features only",
    )
    parser.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="score N random documents (fixed seed) for a quick check; the bin weights and the "
        "noun-lemma prefilter still come from every document",
    )
    args = parser.parse_args(argv)
    if args.sample and args.out == BASELINE:
        raise SystemExit("--sample needs --out, so it does not replace the full baseline")

    raw = [p.read_text() for p in args.documents] if args.documents else wikitext_articles()
    prepared = [strip_inline_code(strip_fenced_code(text)) for text in raw]

    nlp = spacy.load(args.spacy_model)
    docs = [
        mark_placeholders(doc, starts)
        for doc, starts in nlp.pipe(prepared, as_tuples=True, batch_size=8)
    ]
    noun_lemmas = noun_dominant_lemmas(docs)
    prefilter = frozenset(noun_lemmas)
    kept = [(doc, c) for doc in docs if (c := measure(doc, None)).rate_words >= MIN_WORDS]
    arcs = [sum(c.dep_bin_arcs[i] for _, c in kept) for i in range(len(DEP_LENGTH_BINS))]
    weights = [round(a / sum(arcs), 4) for a in arcs]

    total = len(kept)
    if args.sample:
        kept = random.Random(SAMPLE_SEED).sample(kept, min(args.sample, total))
    decider = HttpDecider() if args.decider else None
    counts = [
        c if decider is None else measure(doc, decider, noun_lemmas=prefilter) for doc, c in kept
    ]
    per_doc = [rates(c, weights) for c in counts]
    features = {
        name: {"values": sorted(v for d in per_doc if (v := d[name]) is not None)}
        for name in per_doc[0]
        if any(d[name] is not None for d in per_doc)
    }

    corpus = {
        "name": args.name,
        "documents": len(counts),
        "sampled_from": total if args.sample else None,
        "words": sum(c.rate_words for c in counts),
        "sentences": sum(c.sentences for c in counts),
        "spacy_model": args.spacy_model,
        "decider_features": args.decider or args.decider_from is not None,
    }
    if args.decider_from is not None:
        earlier = earlier_features(args.decider_from, corpus, " ".join(noun_lemmas))
        copied = [name for name in per_doc[0] if name not in features and name in earlier]
        features = {  # keeps the order of `rates`, so the file's diff shows only what changed
            name: features[name] if name in features else earlier[name]
            for name in per_doc[0]
            if name in features or name in copied
        }
        print(f"copied from {args.decider_from}: {', '.join(copied)}")

    baseline = {
        "corpus": corpus,
        "dependency_length_bins": [list(b) for b in DEP_LENGTH_BINS],
        "dependency_length_bin_weights": weights,
        "features": features,
        "noun_lemmas": " ".join(noun_lemmas),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(baseline, indent=1) + "\n")
    print(json.dumps(baseline["corpus"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
