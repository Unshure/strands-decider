"""Build the human baseline that `measure.py` compares documents against.

`measure.py` and `ngrams.py` are in `skills/deslopping-text/scripts/`, and the baseline and the
n-gram reference go in its `baselines/` folder by default.

With no arguments, the script downloads the test and validation splits of WikiText-103
(Wikipedia Good and Featured articles, released 2016, before LLM-written text) from the Hugging
Face Hub and scores every article. Pass your own files or folders to build a baseline for
another genre, such as human-written design docs. Each is prepared as `measure.py` prepares a
document, and a folder gives every markdown and text file under it:

    python examples/complexity_measures/baseline.py                      # WikiText-103
    python examples/complexity_measures/baseline.py docs/ --name design-docs --no-ngrams \\
        --out skills/deslopping-text/scripts/baselines/design-docs.json

The output holds the share of dependency arcs in each sentence-length bin (the weights the
paper standardizes dependency length with) and every document's rates, sorted, so
`measure.py` can place a new document in the human distribution. The decider features are
left out unless you pass `--decider`, which needs a running server and asks one request per
sentence of the corpus. After a change to the parse features only, `--decider-from` copies the
decider features from an earlier baseline of the same documents instead.

The n-gram features are scored against a reference built once from WikiText-103's training
text, without the articles titled like a baseline article (`--build-ngrams`, about a minute
after a 157 MB download). `--build-ngrams` with files or folders builds the reference from them
instead, as `docs_corpus.py` describes for software docs; keep the documents the baseline
scores out of it. Pass `--no-ngrams` to leave the n-gram features out.
WikiText needs `pyarrow`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from spacy.language import Language
from spacy.tokens import Doc

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "skills" / "deslopping-text" / "scripts")
)

from measure import (
    BASELINE,
    DECIDER_RATES,
    DEFAULT_MODEL,
    DEP_LENGTH_BINS,
    MIN_WORDS,
    SPACY_MODEL,
    Counts,
    HttpDecider,
    _prepare,
    load_nlp,
    mark_placeholders,
    measure,
    prepare,
    rates,
)
from ngrams import NgramModel, corpus_sentences

SAMPLE_SEED = 0
"""`--sample` always draws the same documents, so two prompt versions see the same text."""

TEXT_SUFFIXES = (".md", ".markdown", ".mdx", ".txt")
"""The files a folder argument gives."""

WIKITEXT_NAME = "WikiText-103 test+validation (Wikipedia, 2016)"
WIKITEXT = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/{}"
WIKITEXT_FILES = {
    "test": ["test-00000-of-00001.parquet"],
    "validation": ["validation-00000-of-00001.parquet"],
    "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
}
CACHE = Path.home() / ".cache" / "strands-decider" / "wikitext"
"""Downloaded WikiText files. Each 157 MB training file is fetched once, when first needed."""

NGRAMS = BASELINE.with_name("wikitext103-ngrams.npz")
"""The n-gram reference the WikiText baseline is scored against, made by `--build-ngrams`."""

NGRAM_WORDS = 20_000_000
"""Words of WikiText-103 training text in the n-gram reference (`build_ngrams`).

A bigger reference leaves fewer pairs unattested: on the baseline articles, about 410 per 1k
pairs against 0.5M words, 310 against 2M, 205 against 8M and 153 against 20M. The paper does
not give its reference size.
"""

_TITLE = re.compile(r" = [^=].*[^=] = \n")
_HEADING = re.compile(r" (= )+.*( =)+ \n")
_DETOKENIZE = [
    (re.compile(r" @(.)@ "), r"\1"),  # "1 @,@ 000" -> "1,000", "well @-@ known" -> "well-known"
    (re.compile(r" ([.,;:!?)\]}]|'s|n't|'re|'ve|'ll|'d|'m)(?=\s)"), r"\1"),
    (re.compile(r"([(\[{]) "), r"\1"),
]


def _wikitext_lines(split: str) -> Iterator[str]:
    import pyarrow.parquet as pq

    for name in WIKITEXT_FILES[split]:
        path = CACHE / name
        if not path.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(WIKITEXT.format(name), partial)
            partial.rename(path)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=["text"]):
            yield from batch.column(0).to_pylist()


def wikitext_pages(splits: Sequence[str]) -> Iterator[tuple[str, str]]:
    """`(title, text)` of each WikiText-103 article in `splits`, headings dropped and spacing
    restored."""
    for split in splits:
        title, current = "", []
        for line in _wikitext_lines(split):
            if _TITLE.fullmatch(line):
                if current:
                    yield title, "".join(current)
                title, current = line.strip(" =\n"), []
            elif line.strip() and not _HEADING.fullmatch(line):
                for pattern, repl in _DETOKENIZE:
                    line = pattern.sub(repl, line)
                current.append(line.strip() + "\n")
        if current:
            yield title, "".join(current)


def wikitext_articles() -> list[str]:
    """The test and validation articles the baseline scores."""
    return [text for _, text in wikitext_pages(("test", "validation"))]


def _base_title(title: str) -> str:
    """`The Hustler ( film )` -> `the hustler`."""
    return re.sub(r"\s*\(.*\)\s*$", "", title).strip().lower()


def build_ngrams(path: Path, max_words: int) -> NgramModel:
    """Count WikiText-103 training articles in order until `max_words` words; save the model.

    Training articles titled like a baseline article, ignoring a disambiguator in brackets, are
    skipped. The training split repeats one baseline article, "The Hustler ( film )": scored
    against a reference that held it, that article had no unattested pairs at all. Two more
    share a name only ("Tropical Storm Josephine ( 1996 )" against "( 2008 )").
    """
    held_out = {_base_title(title) for title, _ in wikitext_pages(("test", "validation"))}
    seen: dict[str, Any] = {"articles": 0, "words": 0, "skipped": []}

    def texts() -> Iterator[str]:
        for title, text in wikitext_pages(("train",)):
            if _base_title(title) in held_out:
                seen["skipped"].append(title)
                continue
            seen["articles"] += 1
            seen["words"] += len(text.split())
            yield text
            if seen["words"] >= max_words:
                return

    model = NgramModel.build(corpus_sentences(texts()))
    model.info = {
        "source": "WikiText-103 train (Wikipedia, 2016), in order, skipping baseline titles",
        **seen,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


def document_files(paths: Sequence[Path]) -> list[Path]:
    """`paths`, with each folder replaced by the markdown and text files under it."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted(f for f in path.rglob("*") if f.suffix in TEXT_SUFFIXES and f.is_file())
        else:
            files.append(path)
    return files


def build_ngrams_from(files: Sequence[Path], path: Path, source: str) -> NgramModel:
    """Count `files`, prepared as `measure.py` prepares a document; save the model.

    Inline code becomes the word `code` here, where the scorer skips it instead, so the
    reference holds a few pairs and trigrams with `code` that no document is checked for.
    """
    texts = [prepare(f.read_text()) for f in files]
    model = NgramModel.build(corpus_sentences(texts))
    model.info = {
        "source": source,
        "documents": len(texts),
        "words": sum(len(t.split()) for t in texts),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


def parsed(nlp: Language, prepared: Sequence[tuple[str, list[int]]]) -> Iterator[Doc]:
    """Parse each `_prepare` result in turn, with its inline-code placeholders marked."""
    for doc, starts in nlp.pipe(prepared, as_tuples=True, batch_size=8):
        yield mark_placeholders(doc, starts)


def count_lemmas(doc: Doc, nouns: Counter[str], verbs: Counter[str]) -> None:
    """Add `doc`'s noun and verb uses of each lemma. The lemmas used more often as a noun than
    as a verb are the denominal prefilter."""
    for t in doc:
        if t.lemma_.isalpha():
            if t.pos_ == "NOUN":
                nouns[t.lemma_.lower()] += 1
            elif t.pos_ == "VERB":
                verbs[t.lemma_.lower()] += 1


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
    parser.add_argument(
        "documents", nargs="*", type=Path, help="files or folders; default: WikiText-103"
    )
    parser.add_argument("--name", help="the corpus's name in the output; default: the paths")
    parser.add_argument("--out", type=Path, default=BASELINE)
    parser.add_argument("--spacy-model", default=SPACY_MODEL)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--decider", action="store_true", help="also score the decider features with --model"
    )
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
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="the model the decider server answers with, which picks the cutoffs and is "
        f"recorded in the baseline (default {DEFAULT_MODEL})",
    )
    parser.add_argument("--ngrams", type=Path, default=NGRAMS, help="n-gram reference (.npz)")
    parser.add_argument("--no-ngrams", action="store_true", help="leave the n-gram features out")
    parser.add_argument(
        "--build-ngrams",
        action="store_true",
        help="build the n-gram reference into --ngrams, from the documents or else from "
        "WikiText-103's training text, then exit",
    )
    parser.add_argument("--ngram-words", type=int, default=NGRAM_WORDS, metavar="N")
    args = parser.parse_args(argv)
    files = document_files(args.documents)
    name = args.name or (" ".join(p.name for p in args.documents) or WIKITEXT_NAME)
    if args.build_ngrams:
        if files:
            model = build_ngrams_from(files, args.ngrams, name)
        else:
            model = build_ngrams(args.ngrams, args.ngram_words)
        print(json.dumps(model.info, indent=2))
        print(f"wrote {args.ngrams}")
        return 0
    if args.sample and args.out == BASELINE:
        raise SystemExit("--sample needs --out, so it does not replace the full baseline")
    ngrams = None
    if not args.no_ngrams:
        if not args.ngrams.exists():
            raise SystemExit(
                f"no n-gram reference at {args.ngrams}. Build it once with\n"
                "    python examples/complexity_measures/baseline.py --build-ngrams\n"
                "or pass --no-ngrams."
            )
        ngrams = NgramModel.load(args.ngrams)

    raw = [f.read_text() for f in files] if args.documents else wikitext_articles()
    prepared = [_prepare(text) for text in raw]

    nlp = load_nlp(args.spacy_model)
    nouns: Counter[str] = Counter()
    verbs: Counter[str] = Counter()
    kept: list[tuple[int, Counts]] = []  # (index into `prepared`, counts without the decider)
    for i, doc in enumerate(parsed(nlp, prepared)):
        count_lemmas(doc, nouns, verbs)
        if (c := measure(doc, None, ngrams=ngrams)).rate_words >= MIN_WORDS:
            kept.append((i, c))
    noun_lemmas = sorted(lemma for lemma, n in nouns.items() if n > verbs[lemma])
    arcs = [sum(c.dep_bin_arcs[i] for _, c in kept) for i in range(len(DEP_LENGTH_BINS))]
    weights = [round(a / sum(arcs), 4) for a in arcs]

    total = len(kept)
    if args.sample:
        kept = random.Random(SAMPLE_SEED).sample(kept, min(args.sample, total))
    counts = [c for _, c in kept]
    if args.decider:  # parse again rather than hold every parse in memory
        decider, prefilter = HttpDecider(model=args.model), frozenset(noun_lemmas)
        counts = [
            measure(doc, decider, noun_lemmas=prefilter, ngrams=ngrams)
            for doc in parsed(nlp, [prepared[i] for i, _ in kept])
        ]
    per_doc = [rates(c, weights) for c in counts]
    features = {
        name: {"values": sorted(v for d in per_doc if (v := d[name]) is not None)}
        for name in per_doc[0]
        if any(d[name] is not None for d in per_doc)
    }

    corpus = {
        "name": name,
        "documents": len(counts),
        "sampled_from": total if args.sample else None,
        "words": sum(c.rate_words for c in counts),
        "sentences": sum(c.sentences for c in counts),
        "spacy_model": args.spacy_model,
        "decider_features": args.decider or args.decider_from is not None,
        "decider_model": args.model if args.decider else None,
        "ngram_reference": None if ngrams is None else {"file": args.ngrams.name, **ngrams.info},
    }
    if args.decider_from is not None:
        earlier = earlier_features(args.decider_from, corpus, " ".join(noun_lemmas))
        corpus["decider_model"] = json.loads(args.decider_from.read_text())["corpus"].get(
            "decider_model"
        )
        copied = [name for name in DECIDER_RATES if name in earlier]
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
