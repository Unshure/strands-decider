"""Score a text on six psycholinguistic complexity features with a local decider.

**Experimental.** Written to be read. The thresholds, prompts, and prefilters are illustrative,
not a faithful replication of the paper.

The features come from Clark, Martin & Mahowald (2026), *"Why is AI-generated language so hard
to understand?"* Four are read off a spaCy parse; two ask a Strands Decider server a `noul`
question per candidate the parse surfaces.

Deterministic (parse-only):

- **Dependency length.** Mean `|token.i - token.head.i|` across non-root tokens.
- **Object relative clauses.** `relcl` verbs whose own subject is not the antecedent, which
  means the antecedent fills the clause's object slot.
- **Stacked noun compounds.** Maximal chains of three or more nouns joined by `compound`.
- **Word surprisal.** Mean `9 - zipf_frequency` from `wordfreq`, a unigram stand-in for the
  paper's trigram perplexity. A real replication wants KenLM against a matched reference.

Hybrid (parse surfaces candidates, decider judges them):

- **Denominal verbs.** Every `VERB` candidate is asked yes/no.
- **Inanimate subject with animate verb.** Every `(verb, nsubj)` pair with a non-person
  pronoun or a noun subject is asked yes/no. Clear person pronouns are skipped.

One decider request per sentence, batching every `noul` question that sentence raises, so the
state is read once ([designs/inference.md](../../designs/inference.md#asking-many-questions-is-nearly-free)).

The report has four sections: `size` (tokens/sentences/words), raw `totals` per feature, the
per-100 / per-1k `rates` the paper reports, **Flesch Reading Ease** (higher = easier), and a
**reading load** score — a weighted sum of absolute hits, with a per-100-words rate. Totals and
Flesch reward shorter and syntactically simpler documents; rates alone do not.

Start a server, then run the script:

    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8099
    python examples/complexity_measures/measure.py

`STRANDS_DECIDER_URL` overrides the endpoint (default http://127.0.0.1:8099).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import spacy
from spacy.tokens import Doc, Span, Token

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None


PRESENT = 0.5
"""A `noul` score at or above this counts as a positive hit. Tune on your data."""

_FENCED_CODE = re.compile(r"^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\1[ \t]*$", re.DOTALL | re.MULTILINE)
"""A markdown fenced code block: ```…``` or ~~~…~~~, with matching fence lengths.

Stripping before parsing keeps diagram and code noise out of the sentence splitter, which
otherwise reads a Mermaid block as one giant sentence and inflates every count.
"""


def strip_fenced_code(text: str) -> str:
    """Replace every markdown fenced code block in `text` with a blank line."""
    return _FENCED_CODE.sub("", text)


_INLINE_CODE = re.compile(r"`+([^`\n]+)`+")
"""A markdown inline-code span, from a single backtick pair up through longer runs."""


def strip_inline_code(text: str) -> str:
    """Replace every inline `code` span with the placeholder noun `code`.

    Inline identifiers like `PrefixBidirModelState` otherwise fool every token-level metric:
    spaCy reads them as one long word, wordfreq does not know them (so surprisal spikes), and
    the Flesch syllable counter counts vowel groups across an entire camelCase identifier.
    A short known English noun keeps sentence grammar intact without any of that distortion.
    """
    return _INLINE_CODE.sub("code", text)


PERSON_PRONOUNS = frozenset(
    "i me my mine we us our ours you your yours he him his she her hers they them their theirs "
    "who whom whose".split()
)
"""Clearly animate pronouns, skipped before asking the decider about animacy."""


LOAD_WEIGHTS: dict[str, float] = {
    "object_relative_clauses": 2.0,
    "stacked_noun_compounds": 3.0,
    "long_dep_tokens": 0.6,
    "rare_word_tokens": 0.1,
    "denominal_verbs": 0.5,
    "inanimate_animate_pairs": 0.5,
}
"""Points of comprehension load per occurrence, roughly ordered by the paper's cost estimates.

The absolute scale is arbitrary — tune the ratios on a few labelled pairs if accuracy matters.
"""

LONG_DEP_ARC = 6
"""A dependency arc at or above this length counts as a long-arc token."""

RARE_SURPRISAL = 5.0
"""A word with surprisal at or above this counts as rare."""


# --------------------------------------------------------------------------- deterministic


def dep_length(sent: Span) -> tuple[float, int]:
    """Sum of arc lengths and the number of non-root tokens in `sent`."""
    total, edges = 0, 0
    for tok in sent:
        if tok.dep_ == "ROOT" or tok.head is tok:
            continue
        total += abs(tok.i - tok.head.i)
        edges += 1
    return total, edges


def is_object_relative(relcl_verb: Token) -> bool:
    """True when the antecedent of this relcl fills the clause's object slot.

    Heuristic: if the clause verb has its own overt subject distinct from the antecedent,
    the antecedent must be the object. "the book [that she read]" -> ORC; "the woman [who
    read the book]" -> SRC.
    """
    antecedent = relcl_verb.head
    for child in relcl_verb.children:
        if child.dep_ in ("nsubj", "nsubjpass") and child is not antecedent:
            return True
    return False


def count_object_relative_clauses(doc: Doc) -> int:
    return sum(1 for tok in doc if tok.dep_ == "relcl" and is_object_relative(tok))


def _max_compound_depth(tok: Token) -> int:
    kids = [c for c in tok.children if c.dep_ == "compound"]
    return 1 + max((_max_compound_depth(c) for c in kids), default=0) if kids else 0


def count_stacked_compounds(doc: Doc) -> int:
    """Maximal chains of three or more nouns joined by `compound`."""
    chains = 0
    for tok in doc:
        if tok.dep_ == "compound":
            continue  # not the top of its chain
        if any(c.dep_ == "compound" for c in tok.children):
            if 1 + _max_compound_depth(tok) >= 3:
                chains += 1
    return chains


def surprisal(tok: Token) -> float | None:
    """A per-word stand-in for n-gram surprisal using unigram frequency."""
    if zipf_frequency is None or not tok.is_alpha:
        return None
    zipf = zipf_frequency(tok.text.lower(), "en")
    return 10.0 if zipf == 0 else max(0.0, 9.0 - zipf)


def count_syllables(word: str) -> int:
    """A quick vowel-group heuristic. Good enough for Flesch; not a dictionary."""
    word = re.sub(r"^['\"]+|['\"]+$", "", word.lower())
    if not word:
        return 0
    vowels = "aeiouy"
    count, prev = 0, False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev:
            count += 1
        prev = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def flesch_reading_ease(words: int, sentences: int, syllables: int) -> float:
    """206.835 - 1.015 * (words/sents) - 84.6 * (syllables/words). Higher is easier."""
    if words == 0 or sentences == 0:
        return 0.0
    return 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)


# --------------------------------------------------------------------------- hybrid candidates


def denominal_candidates(sent: Span) -> list[Token]:
    """Every alphabetic verb in the sentence. The decider does the filtering."""
    return [t for t in sent if t.pos_ == "VERB" and t.lemma_.isalpha()]


def inanimate_candidates(sent: Span) -> list[tuple[Token, Token]]:
    """`(verb, subject)` pairs whose subject is not a clearly animate pronoun."""
    pairs: list[tuple[Token, Token]] = []
    for tok in sent:
        if tok.pos_ != "VERB":
            continue
        subj = next((c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        if subj is None:
            continue
        if subj.pos_ == "PRON" and subj.text.lower() in PERSON_PRONOUNS:
            continue
        pairs.append((tok, subj))
    return pairs


# --------------------------------------------------------------------------- the questions


def denominal_question(verb: Token) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": f"Is the verb '{verb.text}' in this sentence a noun being used as a verb?",
        "criteria": {
            "true": (
                "the verb is derived from a noun — including technical cases like "
                "'to cache', 'to hash', 'to log', 'to batch', 'to gate', 'to shape', "
                "and everyday cases like 'to bottle' or 'to Google'"
            ),
            "false": "the verb is an ordinary verb that is not derived from a noun",
        },
    }


def inanimate_question(verb: Token, subj: Token) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": (
            f"In this sentence, is the subject '{subj.text}' of the verb '{verb.text}' "
            "inanimate when the verb normally expects an animate subject?"
        ),
        "criteria": {
            "true": "the subject is a thing, concept, or place, and the verb usually takes a person, animal, or agent",
            "false": "the subject is animate, or the verb accepts inanimate subjects without strain",
        },
    }


# --------------------------------------------------------------------------- the client


class HttpDecider:
    """A tiny `urllib` client against a local decider server."""

    def __init__(self, url: str | None = None, timeout: float = 120.0) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        body = {"state": state, "questions": dict(questions)}
        request = urllib.request.Request(
            f"{self.url}/v1/systemone",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"no server at {self.url} ({exc}). Start one with:\n"
                "    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 "
                "--port 8099"
            ) from exc
        return payload["answers"]


# --------------------------------------------------------------------------- aggregate


@dataclass
class Counts:
    tokens: int = 0
    sentences: int = 0
    words: int = 0  # alphabetic tokens, the denominator Flesch wants
    syllables: int = 0
    dep_length_total: float = 0.0
    dep_length_edges: int = 0
    long_dep_tokens: int = 0
    object_relative_clauses: int = 0
    stacked_noun_compounds: int = 0
    surprisal_total: float = 0.0
    surprisal_tokens: int = 0
    rare_word_tokens: int = 0
    denominal_verbs: int = 0
    inanimate_animate_pairs: int = 0
    hits: dict[str, list[str]] = field(default_factory=dict)


def _record(counts: Counts, kind: str, example: str) -> None:
    counts.hits.setdefault(kind, []).append(example)


def measure(doc: Doc, decider: HttpDecider, threshold: float = PRESENT) -> Counts:
    counts = Counts(tokens=sum(1 for _ in doc), sentences=sum(1 for _ in doc.sents))

    for sent in doc.sents:
        total, edges = dep_length(sent)
        counts.dep_length_total += total
        counts.dep_length_edges += edges

        for tok in sent:
            if tok.dep_ != "ROOT" and tok.head is not tok:
                if abs(tok.i - tok.head.i) >= LONG_DEP_ARC:
                    counts.long_dep_tokens += 1
            if tok.dep_ == "relcl" and is_object_relative(tok):
                _record(counts, "object_relative", sent.text.strip())
        for tok in sent:
            if tok.dep_ != "compound" and any(c.dep_ == "compound" for c in tok.children):
                if 1 + _max_compound_depth(tok) >= 3:
                    _record(counts, "stacked_compound", sent.text.strip())

        for tok in sent:
            if tok.is_alpha:
                counts.words += 1
                counts.syllables += count_syllables(tok.text)
            s = surprisal(tok)
            if s is not None:
                counts.surprisal_total += s
                counts.surprisal_tokens += 1
                if s >= RARE_SURPRISAL:
                    counts.rare_word_tokens += 1

        verbs = denominal_candidates(sent)
        pairs = inanimate_candidates(sent)
        if not verbs and not pairs:
            continue

        questions: dict[str, dict[str, Any]] = {}
        for i, v in enumerate(verbs):
            questions[f"den:{i}"] = denominal_question(v)
        for i, (v, s) in enumerate(pairs):
            questions[f"ani:{i}"] = inanimate_question(v, s)

        answers = decider.ask(sent.text, questions)
        for i, v in enumerate(verbs):
            if answers[f"den:{i}"]["noul"] >= threshold:
                _record(counts, "denominal", f"{v.text!r} in: {sent.text.strip()}")
        for i, (v, s) in enumerate(pairs):
            if answers[f"ani:{i}"]["noul"] >= threshold:
                _record(
                    counts, "inanimate_animate", f"{s.text!r} / {v.text!r} in: {sent.text.strip()}"
                )

    counts.object_relative_clauses = count_object_relative_clauses(doc)
    counts.stacked_noun_compounds = count_stacked_compounds(doc)
    counts.denominal_verbs = len(counts.hits.get("denominal", []))
    counts.inanimate_animate_pairs = len(counts.hits.get("inanimate_animate", []))
    return counts


def reading_load(counts: Counts) -> float:
    """Weighted sum of per-feature hits. Larger = more total comprehension work."""
    return sum(LOAD_WEIGHTS[name] * getattr(counts, name) for name in LOAD_WEIGHTS)


def overall_difficulty(flesch: float, load_per_100_words: float) -> float:
    """Combine Flesch and weighted load into one 0-10 difficulty score (higher = harder).

    Flesch contributes `(100 - flesch) / 10`, clamped to 0-10: a Flesch of 100 is easiest,
    a Flesch of 0 is hardest. Load contributes `load_per_100_words / 3`, clamped to 0-10:
    a load of 30 per 100 words saturates. The two halves are averaged.
    """
    flesch_part = max(0.0, min(10.0, (100.0 - flesch) / 10.0))
    load_part = max(0.0, min(10.0, load_per_100_words / 3.0))
    return (flesch_part + load_part) / 2.0


def report(counts: Counts) -> dict[str, Any]:
    tokens = max(counts.tokens, 1)
    sentences = max(counts.sentences, 1)
    edges = max(counts.dep_length_edges, 1)
    surp_tokens = max(counts.surprisal_tokens, 1)
    words = max(counts.words, 1)
    load = reading_load(counts)
    return {
        "size": {
            "tokens": counts.tokens,
            "sentences": counts.sentences,
            "words": counts.words,
        },
        "totals": {
            "object_relative_clauses": counts.object_relative_clauses,
            "stacked_noun_compounds": counts.stacked_noun_compounds,
            "long_dep_tokens": counts.long_dep_tokens,
            "rare_word_tokens": counts.rare_word_tokens,
            "denominal_verbs": counts.denominal_verbs,
            "inanimate_animate_pairs": counts.inanimate_animate_pairs,
        },
        "rates": {
            "mean_dependency_length": round(counts.dep_length_total / edges, 3),
            "mean_word_surprisal": round(counts.surprisal_total / surp_tokens, 3),
            "object_relative_clauses_per_100_sentences": round(
                100 * counts.object_relative_clauses / sentences, 2
            ),
            "stacked_noun_compounds_per_1k_tokens": round(
                1000 * counts.stacked_noun_compounds / tokens, 2
            ),
            "denominal_verbs_per_1k_tokens": round(1000 * counts.denominal_verbs / tokens, 2),
            "inanimate_animate_pairs_per_100_sentences": round(
                100 * counts.inanimate_animate_pairs / sentences, 2
            ),
        },
        "flesch_reading_ease": round(
            flesch_reading_ease(counts.words, counts.sentences, counts.syllables), 2
        ),
        "reading_load": round(load, 2),
        "reading_load_per_100_words": round(100 * load / words, 2),
        "overall_difficulty": round(
            overall_difficulty(
                flesch_reading_ease(counts.words, counts.sentences, counts.syllables),
                100 * load / words,
            ),
            2,
        ),
    }


# --------------------------------------------------------------------------- cli


SAMPLE = Path(__file__).with_name("sample.txt")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("document", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model name (en_core_web_trf is more accurate, heavier)",
    )
    parser.add_argument("--show-hits", action="store_true", help="print each flagged sentence")
    args = parser.parse_args(argv)

    try:
        nlp = spacy.load(args.spacy_model)
    except OSError as exc:
        raise SystemExit(
            f"spaCy model '{args.spacy_model}' is not installed. Run:\n"
            f"    python -m spacy download {args.spacy_model}"
        ) from exc

    doc = nlp(strip_inline_code(strip_fenced_code(args.document.read_text())))
    counts = measure(doc, HttpDecider())
    print(json.dumps(report(counts), indent=2))

    if args.show_hits:
        for kind, examples in counts.hits.items():
            print(f"\n--- {kind} ({len(examples)}) ---")
            for example in examples:
                print(f"  {example}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
