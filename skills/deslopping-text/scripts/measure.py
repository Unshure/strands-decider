"""Score a text on eight psycholinguistic complexity features with a local decider.

**Experimental.** Written to be read. The thresholds, prompts, and prefilters are illustrative,
not a faithful replication of the paper.

The features come from Clark, Martin & Mahowald (2026), *"Why is AI-generated language so hard
to understand?"* Four are read off a spaCy parse, two come from a trigram model of human text,
and two ask a Strands Decider server a `noul` question per candidate the parse surfaces.

N-gram (`ngrams.py`, against the reference the baseline names: WikiText-103 training text, or
software docs for `baselines/docs.json`):

- **Unattested pairs.** Adjacent word pairs the reference never has, per 1,000 pairs.
- **Trigram perplexity.** Modified Kneser-Ney smoothing, as in the paper's KenLM models.

Deterministic (parse-only):

- **Dependency length.** The paper's length-standardized mean arc length (Appendix B.3):
  sentences go into five word-count bins, and the bin means are weighted by the share of
  arcs each bin holds in the human baseline corpus.
- **Object relative clauses.** `relcl` clauses whose antecedent fills the object slot,
  counted separately with a relativizer ("the book that she read") and without one ("the
  book she read").
- **Stacked noun compounds.** Maximal `compound` chains holding three or more common nouns.
- **Word surprisal.** Mean `9 - zipf_frequency` from `wordfreq`. Reported and used for the
  reading load, but left out of `relative_difficulty` now that the n-gram measures exist.

Hybrid (parse surfaces candidates, decider judges them):

- **Denominal verbs.** Every verb whose lemma the human corpus uses mostly as a noun is asked
  yes/no.
- **Inanimate subject with animate verb.** Every active verb whose subject is a common noun,
  a pronoun such as "it" or "this", inline code, or a product name is asked yes/no. Named
  people, organizations, places and events are skipped.

Inline-code spans become the placeholder `code`, which the parse sees but word counts skip.
Markdown heading, list and quote markers and bold are dropped, and each such block starts a
sentence (`strip_markdown`).

One decider request per sentence, batching every `noul` question that sentence raises, so the
state is read once ([designs/inference.md](../../../designs/inference.md#asking-many-questions-is-nearly-free)).

The report has `size`, raw `totals`, `rates` in the paper's units (per 1k words or per 1k
sentences), `human_comparison` (each rate against a human baseline built by
`examples/complexity_measures/baseline.py`: `baselines/wikitext103.json` by default, or
`--baseline baselines/docs.json` for software docs), and
`relative_difficulty`, the mean of those comparisons in standard deviations, where higher is
harder to read. **Flesch Reading Ease**, **reading load** and `overall_difficulty` are this
example's own additions, not the paper's.

Run it on a file:

    python skills/deslopping-text/scripts/measure.py your_document.md --show-hits

`--show-hits` lists the flagged sentences, and `--by-paragraph` the paragraphs that hold them,
the one with the most reading load first.

The decider questions run through `strands-decider ask`, which loads the model for each call.
`--no-decider` skips them and runs only the parse-based checks, in seconds. `--lambda-url`
sends them to the Function URL of a `deploy/lambda` stack, signed with your AWS credentials.
`--decider-url` uses a running `strands-decider serve` instead. The decider is E2B unless
`--model` opts in to E4B; the model picks the cutoffs (`CUTOFFS`).
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

try:
    from .extractors._common import inline_markdown
    from .ngrams import NgramModel, NgramScore, sentences
except ImportError:  # run as a script, or imported with this directory on sys.path
    from extractors._common import inline_markdown
    from ngrams import NgramModel, NgramScore, sentences


E2B = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
E4B = "StrandsAgents/strands-decider-E4B-gemma4-v2-2611"

DEFAULT_MODEL = E2B
"""The decider `ask` loads, and the model the maintainers' Lambda stack serves. Pass `--model`
with `E4B` to opt in to the larger model, which also runs the inanimate-subject check and
scored the Wikipedia baseline's decider features."""


@dataclass(frozen=True)
class Cutoffs:
    """A decider model's yes-probability cutoffs. `inanimate=None` leaves that check out."""

    denominal: float
    inanimate: float | None


CUTOFFS = {
    E2B: Cutoffs(denominal=0.2, inanimate=None),
    E4B: Cutoffs(denominal=0.5, inanimate=0.5),
}
"""Per decider model.

Denominal verbs: on 407 WikiText verb uses inside the prefilter, labelled from Clark & Clark's
denominal verbs and NOMLEX's verb-first nouns, E2B at 0.2 finds 47% of the denominal uses at
77% precision, and E4B at 0.5 finds 53% at 72% (ROC AUC 0.67 against 0.56).

Inanimate subjects: on 104 hand-labelled candidates (Wikipedia, the vLLM design doc and a dense
snippet; 12 right, 24 unclear, 68 wrong), E4B with the current prompt scores ROC AUC 0.95 and
at 0.5 says yes to 14: 10 right, 3 unclear, 1 wrong. E2B scores 0.49, no better than chance,
so the check is off for it. The candidates were drawn from earlier prompts' yes answers, so
recall is measured only within them.
"""


def cutoffs_for(model: str) -> Cutoffs:
    """`CUTOFFS[model]`, or the default model's, with a warning, for a model without its own."""
    if model not in CUTOFFS:
        print(f"warning: no cutoffs for {model}, so using {DEFAULT_MODEL}'s", file=sys.stderr)
    return CUTOFFS.get(model, CUTOFFS[DEFAULT_MODEL])


BASELINE = Path(__file__).with_name("baselines") / "wikitext103.json"
"""Human reference: per-document rates and dependency-length bin weights (`baseline.py`)."""

SPACY_MODEL = "en_core_web_trf"
"""The parser the paper used. The baseline must be built with the parser documents use."""

MIN_WORDS = 200
"""Below this, a handful of hits swings every rate: the baseline skips such documents, and the
report marks them `short_document`."""

_FENCED_CODE = re.compile(
    r"^[ \t]*(?:>[ \t]*)*(`{3,}|~{3,}).*?^[ \t]*(?:>[ \t]*)*\1[ \t]*$", re.DOTALL | re.MULTILINE
)
"""A markdown fenced code block: ```…``` or ~~~…~~~, with matching fence lengths, also inside a
blockquote (`> ```…`).

Stripping before parsing keeps diagram and code noise out of the sentence splitter, which
otherwise reads a Mermaid block as one giant sentence and inflates every count.
"""


def strip_fenced_code(text: str) -> str:
    """Replace every markdown fenced code block in `text` with a blank line."""
    return _FENCED_CODE.sub("", text)


_INLINE_CODE = re.compile(r"`+([^`\n]+)`+")
"""A markdown inline-code span, from a single backtick pair up through longer runs."""


PLACEHOLDER = "code"


def strip_inline_code(text: str) -> tuple[str, list[int]]:
    """Replace every inline `code` span with the placeholder noun `code`.

    Inline identifiers like `PrefixBidirModelState` otherwise fool every token-level metric:
    spaCy reads them as one long word, wordfreq does not know them (so surprisal spikes), and
    the Flesch syllable counter counts vowel groups across an entire camelCase identifier.
    A short known English noun keeps sentence grammar intact without any of that distortion.

    Returns the new text and the character offset of each placeholder.
    """
    parts: list[str] = []
    starts: list[int] = []
    length = last = 0
    for match in _INLINE_CODE.finditer(text):
        parts.append(text[last : match.start()])
        length += match.start() - last
        starts.append(length)
        parts.append(PLACEHOLDER)
        length += len(PLACEHOLDER)
        last = match.end()
    parts.append(text[last:])
    return "".join(parts), starts


def mark_placeholders(doc: Doc, starts: Sequence[int]) -> Doc:
    """Record which tokens are inline-code placeholders, so word counts can skip them."""
    at = set(starts)
    doc.user_data["placeholders"] = {t.i for t in doc if t.idx in at}
    return doc


_BLOCK_START = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|\d+[.)][ \t]+|>[ \t]?)")
"""The marker that opens a markdown heading, list item or blockquote line."""

_BOLD = re.compile(r"(\*\*|__)(.+?)\1")


def strip_markdown(text: str) -> str:
    """Drop heading, list and quote markers and bold, and start each such block a paragraph.

    spaCy does not know markdown. Without this, a heading with no full stop runs into the
    sentence after it, and a bullet such as `- **The build.**` runs into the end of the bullet
    before it. Each merge invents long dependency arcs that the prose does not have. The blank
    line put before every block is a paragraph break, which `markdown_paragraphs` turns into a
    sentence boundary. Single newlines inside a paragraph stay, so hard-wrapped prose is not cut.
    """
    lines = []
    for line in _BOLD.sub(r"\2", text).split("\n"):
        line, starts_block = _BLOCK_START.subn("", line, count=1)
        if starts_block:
            lines.append("")
        lines.append(line)
    return "\n".join(lines)


_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*\n", re.DOTALL)
_LINK_DEFINITION = re.compile(r"^[ \t]{0,3}\[[^\]\n]+\]:[ \t]+\S.*$", re.MULTILINE)
_TABLE_ROW = re.compile(r"^[ \t]*\|.*$", re.MULTILINE)
_NON_PROSE_ELEMENT = re.compile(
    r"<(script|style|pre)\b[^>]*>.*?</\1\s*>", re.DOTALL | re.IGNORECASE
)


def strip_markup(text: str) -> str:
    """Drop what a reader of rendered markdown does not read as prose: YAML front matter, link
    definitions, table rows, scripts, styles, `<pre>` blocks, HTML tags and comments, and
    images. Links keep their text."""
    for pattern in (_FRONT_MATTER, _LINK_DEFINITION, _TABLE_ROW, _NON_PROSE_ELEMENT):
        text = pattern.sub("", text)
    return inline_markdown(text)


_MARK = "\x00"
"""Put in front of each placeholder while `strip_markdown` runs, to find its offset after."""


def _prepare(text: str) -> tuple[str, list[int]]:
    """`prepare(text)`, and the character offset of each inline-code placeholder in it."""
    clean, starts = strip_inline_code(strip_fenced_code(text.replace(_MARK, "")))
    bounds = [0, *starts, len(clean)]
    marked = _MARK.join(clean[a:b] for a, b in pairwise(bounds))
    pieces = strip_markdown(strip_markup(marked)).split(_MARK)
    return "".join(pieces), list(accumulate(len(p) for p in pieces[:-1]))


def prepare(text: str) -> str:
    """Every preprocessing step, in order: fenced code, inline code, markup, then markdown
    markers."""
    return _prepare(text)[0]


def parse(nlp: Any, text: str) -> Doc:
    """Parse markdown `text` after `prepare`, with the inline-code placeholders marked."""
    clean, starts = _prepare(text)
    return mark_placeholders(nlp(clean), starts)


def _after_paragraph_break(tok: Token) -> bool:
    """True for the first word after a blank line."""
    if tok.i == 0 or tok.is_space:
        return False
    prev = tok.doc[tok.i - 1]
    return prev.is_space and prev.text.count("\n") >= 2


@Language.component("markdown_paragraphs")
def markdown_paragraphs(doc: Doc) -> Doc:
    """Start a sentence after every paragraph break, before the parser picks the rest."""
    for tok in doc[1:]:
        if _after_paragraph_break(tok):
            tok.is_sent_start = True
    return doc


def paragraphs(doc: Doc) -> list[Span]:
    """The paragraphs of a parsed `doc`, without the whitespace around them. `strip_markdown`
    makes each heading, list item and quote line a paragraph of its own, and a paragraph break
    always starts a sentence, so no sentence spans two paragraphs."""
    bounds = [0, *(tok.i for tok in doc if _after_paragraph_break(tok)), len(doc)]
    spans = []
    for start, end in pairwise(bounds):
        while start < end and doc[start].is_space:
            start += 1
        while end > start and doc[end - 1].is_space:
            end -= 1
        if start < end:
            spans.append(doc[start:end])
    return spans


def load_nlp(name: str) -> Language:
    """The spaCy pipeline with `markdown_paragraphs` in front of the parser."""
    try:
        nlp = spacy.load(name)
    except OSError as exc:
        raise SystemExit(
            f"spaCy model '{name}' is not installed. Run:\n    python -m spacy download {name}"
        ) from exc
    nlp.add_pipe("markdown_paragraphs", before="parser")
    return nlp


INANIMATE_PRONOUNS = frozenset({"it", "this", "that", "these", "those", "which"})
"""Pronoun subjects that can stand for a thing, so the decider is asked about them."""

WH_TAGS = frozenset({"WDT", "WP", "WP$", "WRB"})
"""Penn tags of relativizers: that/which, who/whom, whose, where/when/why."""

ADVERBIAL_HEADS = frozenset(
    "time way reason day moment year week month night hour minute season".split()
)
"""Nouns whose reduced relative clause usually tells when, how or why ("the day [she left]",
"the way [he spoke]") rather than having the noun as its object."""

DEP_LENGTH_BINS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 30))
"""Sentence-length bins in words (punctuation not counted), from the paper's Appendix B.3.

Sentences over 30 words are left out of dependency length.
"""

DIFFICULTY_RATES: tuple[str, ...] = (
    "object_relatives_with_relativizer_per_1k_words",
    "object_relatives_without_relativizer_per_1k_words",
    "denominal_verbs_per_1k_sentences",
    "inanimate_animate_pairs_per_1k_sentences",
    "dependency_length",
    "stacked_noun_compounds_per_1k_words",
    "unattested_pairs_per_1k_pairs",
    "trigram_perplexity",
)
"""The rates that enter `relative_difficulty`, each harder to read the higher it goes (paper,
Section 3.1). An object relative counts with or without its relativizer: either is harder
than a subject relative. `mean_word_surprisal` is reported but left out.
"""


LOAD_WEIGHTS: dict[str, float] = {
    "object_relative_clauses": 2.0,
    "stacked_noun_compounds": 3.0,
    "long_dep_tokens": 0.6,
    "rare_word_tokens": 0.1,
    "denominal_verbs": 0.5,
    "inanimate_animate_pairs": 0.5,
}
"""Points of comprehension load per occurrence, chosen by hand. The paper gives no weights.

The absolute scale is arbitrary — tune the ratios on a few labelled pairs if accuracy matters.
"""

LONG_DEP_ARC = 6
"""A dependency arc at or above this length counts as a long-arc token."""

RARE_SURPRISAL = 5.0
"""A word with surprisal at or above this counts as rare."""


# --------------------------------------------------------------------------- deterministic


def dep_length_bin(sent: Span) -> tuple[int, int, int] | None:
    """`(bin, total arc length, arcs)` for `sent`, or None when it falls outside every bin.

    Lengths count words between the two ends, skipping punctuation, and arcs with a
    punctuation end or at the root are left out, as in the paper.
    """
    words = [t for t in sent if not (t.is_punct or t.is_space)]
    index = next((i for i, (lo, hi) in enumerate(DEP_LENGTH_BINS) if lo <= len(words) <= hi), None)
    if index is None:
        return None
    position = {t.i: k for k, t in enumerate(words)}
    arcs = [
        abs(position[t.i] - position[t.head.i])
        for t in words
        if t.dep_ != "ROOT" and t.head != t and t.head.i in position
    ]
    return index, sum(arcs), len(arcs)


def object_relative(relcl_verb: Token) -> str | None:
    """`"with"` or `"without"` a relativizer when this `relcl` is an object relative, else None.

    "the book [that she read]" -> "with"; "the book [she read]" -> "without"; "the woman
    [who read it]", "the place [where she lives]", "the person [to whom I spoke]" and "the
    man [whose car I fixed]" -> None. A reduced clause is not an object relative when it
    modifies a time, manner or reason ("the year [she left]", "by the time [the crews
    passed]"), when its verb is "be" ("half the song [it is]"), or when the gap is the subject
    of a clause under the verb ("the forms [he posits were provoked]") -> None.
    """
    kids = list(relcl_verb.children)
    if not any(c.dep_ in ("nsubj", "nsubjpass") and c.tag_ not in WH_TAGS for c in kids):
        return None
    relativizer = next(  # the small parser sometimes tags a relativizer "that" IN, not WDT
        (
            t
            for t in relcl_verb.subtree
            if t.i < relcl_verb.i
            and (t.tag_ in WH_TAGS or (t.lower_ == "that" and t.head == relcl_verb))
        ),
        None,
    )
    head = relcl_verb.head
    not_object = (
        any(c.dep_ == "dobj" for c in kids)
        or head.ent_type_ in ("DATE", "TIME")
        or head.lemma_.lower() in ADVERBIAL_HEADS
        or relcl_verb.lemma_ == "be"
        or any(
            c.dep_ == "ccomp" and not any(g.dep_ in ("nsubj", "nsubjpass") for g in c.children)
            for c in kids
        )
    )
    if relativizer is not None:
        if relativizer.head != relcl_verb:
            return None
        if relativizer.dep_ == "dobj":
            return "with"
        # The small parser can label an object "that" as a complementizer (`mark`); the
        # clause then has no object of its own, and the reduced-clause checks decide.
        is_mark = relativizer.lower_ == "that" and relativizer.dep_ == "mark"
        return "with" if is_mark and not not_object else None
    return None if not_object else "without"


def _in_adjective_hyphen_word(tok: Token) -> bool:
    """True for a word inside a hyphenated word with a part that is not a common noun.

    "low-level" and "last-write-wins" act as adjectives, so their nouns do not stack; every
    part of "reader-patience" is a noun, so it still does.
    """
    doc, parts = tok.doc, [tok]
    i = tok.i  # walk left over "word-" pieces written without spaces
    while (
        i >= 2 and doc[i - 1].text == "-" and not (doc[i - 2].whitespace_ or doc[i - 1].whitespace_)
    ):
        i -= 2
        parts.append(doc[i])
    i = tok.i  # and right over "-word" pieces
    while (
        i + 2 < len(doc)
        and doc[i + 1].text == "-"
        and not (doc[i].whitespace_ or doc[i + 1].whitespace_)
    ):
        i += 2
        parts.append(doc[i])
    return len(parts) > 1 and any(p.pos_ != "NOUN" for p in parts)


def _compound_nouns(tok: Token) -> int:
    """Common nouns in the `compound` chain under `tok`, `tok` included."""
    own = 1 if tok.pos_ == "NOUN" and not _in_adjective_hyphen_word(tok) else 0
    return own + sum(_compound_nouns(c) for c in tok.children if c.dep_ == "compound")


def is_stacked_compound_head(tok: Token) -> bool:
    """True for the head of a maximal `compound` chain holding three or more common nouns.

    Proper nouns are not counted, so names like "New York City" do not qualify.
    """
    if tok.dep_ == "compound" or not any(c.dep_ == "compound" for c in tok.children):
        return False
    return _compound_nouns(tok) >= 3


def _compound_chain(tok: Token) -> str:
    """The words of a compound chain headed by `tok`, in text order."""
    chain, stack = [tok], [tok]
    while stack:
        for child in stack.pop().children:
            if child.dep_ == "compound":
                chain.append(child)
                stack.append(child)
    return " ".join(t.text for t in sorted(chain, key=lambda t: t.i))


def surprisal(tok: Token) -> float | None:
    """A word's unigram surprisal, `9 - zipf_frequency`, for the reading load's rare words."""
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


def denominal_candidates(sent: Span, noun_lemmas: frozenset[str] | None) -> list[Token]:
    """Verbs whose lemma the human corpus uses mostly as a noun, as in the paper.

    With `noun_lemmas=None` every alphabetic verb is a candidate.
    """
    return [
        t
        for t in sent
        if t.pos_ == "VERB"
        and t.lemma_.isalpha()
        and (noun_lemmas is None or t.lemma_.lower() in noun_lemmas)
    ]


def inanimate_candidates(sent: Span) -> list[tuple[Token, Token]]:
    """`(verb, subject)` pairs of active verbs whose subject could be inanimate.

    The paper asks about subjects that are "an inanimate noun, a pronoun such as it or this,
    or a code span". Here that is a common noun, one of `INANIMATE_PRONOUNS`, an inline-code
    placeholder, or a proper noun tagged as a product or not tagged at all ("vLLM knows").
    Named people, organizations, places and events are left out: "Iraq invaded" and "the
    Guardian noted" are ordinary metonymy, which this example chooses not to count. Passive
    subjects ("the file was deleted") are left out, as in the paper.
    """
    placeholders = sent.doc.user_data.get("placeholders", set())
    pairs: list[tuple[Token, Token]] = []
    for tok in sent:
        if tok.pos_ != "VERB":
            continue
        subj = next((c for c in tok.children if c.dep_ == "nsubj"), None)
        if subj is None:
            continue
        if (
            subj.pos_ == "NOUN"
            or subj.lower_ in INANIMATE_PRONOUNS
            or subj.i in placeholders
            or (subj.pos_ == "PROPN" and subj.ent_type_ in ("", "PRODUCT"))
        ):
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
    """Ask whether a thing is given a mind, a body or a will, and name the ordinary uses that do
    not count: a thing causing, showing or undergoing something ("conditions forced", "the
    report says"), and a group standing for its members ("the magazine liked")."""
    return {
        "type": "noul",
        "instructions": (
            f"In this sentence, the subject of the verb '{verb.text}' is '{subj.text}'. Is "
            f"'{subj.text}' a thing, idea or piece of software described as doing something that "
            f"only a person or animal can really do, such as wanting, knowing, refusing, eating "
            f"or living somewhere?"
        ),
        "criteria": {
            "true": (
                "a non-living subject is given a mind, a body or a will: 'the parser chokes on the "
                "comma', 'the cache forgets old entries', 'the API wants a token', 'the build "
                "complains about the flag'"
            ),
            "false": (
                "the subject is a person, animal or group of people, or a group standing for its "
                "members ('the newspaper praised the film'); or the verb is an ordinary way to say "
                "that a thing causes, contains, shows or undergoes something: 'rising costs pushed "
                "prices up', 'the flood damaged homes', 'the scandal split the party', 'the "
                "bridge has cracked', 'the table shows the totals', 'the evidence points to fraud'"
            ),
        },
    }


# --------------------------------------------------------------------------- the client


class HttpDecider:
    """A tiny `urllib` client against a decider server's `/v1/systemone`.

    `judge` sends one request per sentence with every question about it, and runs
    `concurrency` requests at once. A request that fails with a 429 or a 5xx, or times out, is
    retried `RETRIES` times.
    """

    RETRIES = 3
    """Lambda returns 502 and 500 for a while after an environment times out, and 429 when it
    throttles; three retries with a growing wait ride out both."""

    def __init__(
        self,
        url: str | None = None,
        timeout: float = 120.0,
        concurrency: int = 1,
        model: str = DEFAULT_MODEL,
    ) -> None:
        """`model` names the model the server answers with, which picks the cutoffs."""
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.concurrency = concurrency
        self.model = model

    def _request(self, method: str, path: str, body: bytes | None) -> urllib.request.Request:
        headers = {"content-type": "application/json"} if body is not None else {}
        return urllib.request.Request(
            f"{self.url}/{path}", data=body, headers=headers, method=method
        )

    def _unreachable(self, exc: Exception) -> SystemExit:
        return SystemExit(
            f"no server at {self.url} ({exc}). Start one with:\n"
            f"    strands-decider serve {DEFAULT_MODEL} --port 8099"
        )

    def _call(self, method: str, path: str, body: bytes | None = None) -> dict[str, Any]:
        for attempt in range(self.RETRIES + 1):
            try:
                request = self._request(method, path, body)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:500]
                if (exc.code != 429 and exc.code < 500) or attempt == self.RETRIES:
                    message = f"{method} {self.url}/{path}: HTTP {exc.code}: {detail}"
                    raise SystemExit(message) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == self.RETRIES:
                    raise self._unreachable(exc) from exc
            time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")

    def ask(
        self, state: str, questions: Mapping[str, dict[str, Any]]
    ) -> Mapping[str, dict[str, Any]]:
        body = json.dumps({"state": state, "questions": dict(questions)}).encode()
        return self._call("POST", "v1/systemone", body)["answers"]

    def judge(self, found: Sequence[Candidate]) -> list[float]:
        """The yes-probability of each candidate: one request per sentence, with its questions.

        Sentences are grouped by their text, so the same sentence in two documents, or the
        same question asked twice, is sent once.
        """
        groups: dict[str, dict[str, dict[str, Any]]] = {}  # sentence -> question id -> question
        where: list[tuple[str, str]] = []
        for c in found:
            text, instructions = _key(c)
            qs = groups.setdefault(text, {})
            qid = next((k for k, q in qs.items() if q["instructions"] == instructions), None)
            if qid is None:
                qid = str(len(qs))
                qs[qid] = c.question
            where.append((text, qid))

        def one(item: tuple[str, dict[str, dict[str, Any]]]) -> tuple[str, Mapping[str, Any]]:
            return item[0], self.ask(*item)

        with ThreadPoolExecutor(max(self.concurrency, 1)) as pool:
            answers = dict(pool.map(one, groups.items()))
        return [answers[text][qid]["noul"] for text, qid in where]


class LambdaDecider(HttpDecider):
    """The Function URL of a `deploy/lambda` stack, with SigV4-signed requests.

    The URL takes only signed requests, so this needs `botocore` and AWS credentials for a
    principal with `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` on the function,
    from the usual places (environment, `~/.aws`, a profile). One execution environment serves
    one request at a time, so `concurrency` sets how many environments the run can use.
    """

    def __init__(self, url: str | None = None, concurrency: int = 8) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_LAMBDA_URL")
        if not url:
            raise SystemExit("no Function URL: pass --lambda-url or set STRANDS_DECIDER_LAMBDA_URL")
        m = re.match(r"https://[^.]+\.lambda-url\.([a-z0-9-]+)\.on\.aws", url)
        if not m:
            raise SystemExit(f"not a Lambda Function URL: {url}")
        # A Lambda function runs at most 900 s, so no request can take longer than that.
        super().__init__(url, timeout=900.0, concurrency=concurrency)
        self.region = m.group(1)
        try:
            from botocore.session import Session
        except ImportError as exc:
            raise SystemExit("--lambda-url needs botocore: pip install botocore") from exc
        self.credentials = Session().get_credentials()
        if self.credentials is None:
            raise SystemExit("no AWS credentials found for the SigV4 signature")

    def _request(self, method: str, path: str, body: bytes | None) -> urllib.request.Request:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        url = f"{self.url}/{path}"
        headers = {"content-type": "application/json"} if body is not None else {}
        signed = AWSRequest(method=method, url=url, data=body, headers=headers)
        # Signed per attempt: a signature is valid for 5 minutes, and a retry can come later.
        SigV4Auth(self.credentials.get_frozen_credentials(), "lambda", self.region).add_auth(signed)
        return urllib.request.Request(url, data=body, headers=dict(signed.headers), method=method)

    def _unreachable(self, exc: Exception) -> SystemExit:
        return SystemExit(f"no answer from {self.url} ({exc})")

    def wait_until_healthy(self, timeout: float = 900.0) -> None:
        """Call `GET /health` until it answers, and take `model` from its answer. After a
        deploy, the first answer can take several minutes while a new environment reads the
        model files."""
        print(f"checking {self.url}/health", file=sys.stderr)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.model = self._call("GET", "health").get("model") or self.model
                return
            except SystemExit:
                if time.monotonic() > deadline:
                    raise


def _key(c: Candidate) -> tuple[str, str]:
    return " ".join(c.sent.text.split()), c.question["instructions"]


class AskDecider:
    """Answers candidates with the `strands-decider ask` CLI. No server needed.

    Each `ask` call loads the model, which takes about 20 s on an Apple laptop, so the
    candidates go in as few calls as possible. The state is a numbered list of the sentences,
    and each question names its sentence. `chunk` caps the questions per call, to stay inside
    the model's context.
    """

    def __init__(
        self, model: str = DEFAULT_MODEL, device: str | None = None, chunk: int = 150
    ) -> None:
        self.model, self.device, self.chunk = model, device, chunk

    def judge(self, found: Sequence[Candidate]) -> list[float]:
        # The same question about the same sentence is asked once, however often it appears.
        unique: dict[tuple[str, str], int] = {}
        firsts: list[Candidate] = []
        for c in found:
            if _key(c) not in unique:
                unique[_key(c)] = len(firsts)
                firsts.append(c)
        scores: list[float] = []
        for start in range(0, len(firsts), self.chunk):
            scores += self._call(firsts[start : start + self.chunk])
        return [scores[unique[_key(c)]] for c in found]

    def _call(self, batch: Sequence[Candidate]) -> list[float]:
        numbers: dict[str, int] = {}
        for c in batch:
            numbers.setdefault(" ".join(c.sent.text.split()), len(numbers) + 1)
        state = "\n".join(f"Sentence {n}: {text}" for text, n in numbers.items())
        cmd = ["strands-decider", "ask", self.model, "--state", state, "--json"]
        if self.device:
            cmd += ["--device", self.device]
        for c in batch:
            n = numbers[" ".join(c.sent.text.split())]
            q = c.question
            cmd += [
                "--noul",
                f"In sentence {n}: {q['instructions']} "
                f"Yes if {q['criteria']['true']}. No if {q['criteria']['false']}.",
            ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise SystemExit(
                "`strands-decider` is not on PATH: pip install strands-decider"
            ) from exc
        if result.returncode:
            raise SystemExit(f"strands-decider ask failed: {result.stderr.strip()[-2000:]}")
        answers = json.loads(result.stdout)["answers"]
        return [answers[f"noul_{i}"]["noul"] for i in range(len(batch))]


# --------------------------------------------------------------------------- aggregate


@dataclass
class Counts:
    tokens: int = 0
    sentences: int = 0
    words: int = 0  # alphabetic tokens, the denominator Flesch wants
    rate_words: int = 0  # non-punctuation tokens, the paper's per-1k-words denominator
    syllables: int = 0
    dep_bin_lengths: list[int] = field(default_factory=lambda: [0] * len(DEP_LENGTH_BINS))
    dep_bin_arcs: list[int] = field(default_factory=lambda: [0] * len(DEP_LENGTH_BINS))
    long_dep_tokens: int = 0
    orc_with_relativizer: int = 0
    orc_without_relativizer: int = 0
    stacked_noun_compounds: int = 0
    surprisal_total: float = 0.0
    surprisal_tokens: int = 0
    rare_word_tokens: int = 0
    denominal_verbs: int | None = None  # None when the decider was skipped
    inanimate_animate_pairs: int | None = None  # also None when the model's check is off
    decider_model: str | None = None
    ngram: NgramScore | None = None  # None without an n-gram reference
    hits: dict[str, list[str]] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)

    @property
    def object_relative_clauses(self) -> int:
        return self.orc_with_relativizer + self.orc_without_relativizer


@dataclass(frozen=True)
class Flag:
    """One flagged construction: what kind, the sentence it is in, and the words involved."""

    kind: str
    sentence: str
    detail: str


LONG_DEP_FLAG = 3
"""A sentence with at least this many long-arc tokens is flagged as a long-dependency sentence."""


def _record(counts: Counts, kind: str, example: str) -> None:
    counts.hits.setdefault(kind, []).append(example)


def _flag(counts: Counts, kind: str, sent: Span, detail: str) -> None:
    counts.flags.append(Flag(kind, " ".join(sent.text.split()), detail))


def measure(
    doc: Doc,
    decider: HttpDecider | AskDecider | None,
    cutoffs: Cutoffs | None = None,
    noun_lemmas: frozenset[str] | None = None,
    ngrams: NgramModel | None = None,
    ask_inanimate: bool = True,
) -> Counts:
    """Count every feature in `doc`. With `decider=None` the two hybrid features stay None,
    and with `ngrams=None` the two n-gram features do.

    `cutoffs` defaults to those of the decider's model. `noun_lemmas` limits denominal-verb
    candidates to verbs with those lemmas. Inline-code placeholders marked by `parse` are left
    out of word counts, surprisal and n-grams. `ask_inanimate=False` skips the inanimate-subject
    check, for text such as docstrings where "Returns the..." is normal style; so does a model
    whose cutoffs leave it out.
    """
    counts = Counts(tokens=len(doc), sentences=sum(1 for _ in doc.sents))
    placeholders = doc.user_data.get("placeholders", set())
    if ngrams is not None:
        skip = frozenset(doc[i].idx for i in placeholders)
        counts.ngram = ngrams.score(sentences(doc.text, skip))

    for sent in doc.sents:
        binned = dep_length_bin(sent)
        if binned is not None:
            index, total, arcs = binned
            counts.dep_bin_lengths[index] += total
            counts.dep_bin_arcs[index] += arcs

        far: list[Token] = []
        for tok in sent:
            if tok.dep_ != "ROOT" and tok.head != tok:
                if abs(tok.i - tok.head.i) >= LONG_DEP_ARC:
                    far.append(tok)
            if tok.dep_ == "relcl":
                kind = object_relative(tok)
                if kind == "with":
                    counts.orc_with_relativizer += 1
                elif kind == "without":
                    counts.orc_without_relativizer += 1
                if kind is not None:
                    _record(counts, f"object_relative_{kind}", sent.text.strip())
                    _flag(counts, "object_relative", sent, f"{tok.head.text} … {tok.text}")
            if is_stacked_compound_head(tok):
                counts.stacked_noun_compounds += 1
                _record(counts, "stacked_compound", sent.text.strip())
                _flag(counts, "stacked_compound", sent, _compound_chain(tok))
            if tok.i in placeholders:
                continue
            if not (tok.is_punct or tok.is_space):
                counts.rate_words += 1
            if tok.is_alpha:
                counts.words += 1
                counts.syllables += count_syllables(tok.text)
            s = surprisal(tok)
            if s is not None:
                counts.surprisal_total += s
                counts.surprisal_tokens += 1
                if s >= RARE_SURPRISAL:
                    counts.rare_word_tokens += 1
                    _record(counts, "rare_word", tok.text)

        counts.long_dep_tokens += len(far)
        if len(far) >= LONG_DEP_FLAG:
            words = [t for t in far if not t.is_punct]
            pairs = ", ".join(f"{t.text} -> {t.head.text}" for t in words)
            if len(words) < len(far):
                pairs += f", and {len(far) - len(words)} punctuation marks"
            _flag(
                counts, "long_dependency", sent, f"{len(far)} words far from their head ({pairs})"
            )

    if decider is not None:
        cutoffs = cutoffs or cutoffs_for(decider.model)
        found = candidates(doc, ask_inanimate and cutoffs.inanimate is not None, noun_lemmas)
        apply_answers(counts, found, decider.judge(found), cutoffs)
        counts.decider_model = decider.model
    return counts


def measure_paragraph(doc: Doc, paragraph: Span) -> Counts:
    """`measure` on one paragraph of `doc`, with its parse, without the decider or n-grams."""
    sub = paragraph.as_doc()
    placeholders = doc.user_data.get("placeholders", set())
    sub.user_data["placeholders"] = {
        i - paragraph.start for i in placeholders if paragraph.start <= i < paragraph.end
    }
    return measure(sub, None)


@dataclass(frozen=True)
class Candidate:
    """One yes/no question for the decider about one word or pair in one sentence."""

    kind: str  # "denominal" or "inanimate_animate"
    sent: Span
    question: dict[str, Any]
    detail: str
    example: str


def candidates(
    doc: Doc, ask_inanimate: bool = True, noun_lemmas: frozenset[str] | None = None
) -> list[Candidate]:
    """Every decider question `doc` raises, in text order.

    `noun_lemmas` limits denominal-verb candidates as in `measure`.
    """
    found: list[Candidate] = []
    for sent in doc.sents:
        text = sent.text.strip()
        for v in denominal_candidates(sent, noun_lemmas):
            found.append(
                Candidate(
                    "denominal", sent, denominal_question(v), v.text, f"{v.text!r} in: {text}"
                )
            )
        if ask_inanimate:
            for v, subj in inanimate_candidates(sent):
                found.append(
                    Candidate(
                        "inanimate_animate",
                        sent,
                        inanimate_question(v, subj),
                        f"{subj.text} {v.text}",
                        f"{subj.text!r} / {v.text!r} in: {text}",
                    )
                )
    return found


def apply_answers(
    counts: Counts,
    found: Sequence[Candidate],
    scores: Sequence[float],
    cutoffs: Cutoffs = CUTOFFS[DEFAULT_MODEL],
) -> None:
    """Record every candidate the decider said yes to, and recount the two decider features.
    With `cutoffs.inanimate=None` the inanimate-subject feature stays None."""
    cutoff = {"inanimate_animate": cutoffs.inanimate, "denominal": cutoffs.denominal}
    for c, score in zip(found, scores, strict=True):
        threshold = cutoff[c.kind]
        if threshold is not None and score >= threshold:
            _record(counts, c.kind, c.example)
            _flag(counts, c.kind, c.sent, c.detail)
    counts.denominal_verbs = len(counts.hits.get("denominal", []))
    counts.inanimate_animate_pairs = (
        None if cutoffs.inanimate is None else len(counts.hits.get("inanimate_animate", []))
    )


def standardized_dependency_length(counts: Counts, weights: Sequence[float]) -> float | None:
    """Bin means weighted by the human corpus's share of arcs per bin (paper, Appendix B.3).

    Bins the document has no arcs in are left out and the remaining weights renormalized.
    """
    present = [i for i, arcs in enumerate(counts.dep_bin_arcs) if arcs]
    total_weight = sum(weights[i] for i in present)
    if not total_weight:
        return None
    return (
        sum(weights[i] * counts.dep_bin_lengths[i] / counts.dep_bin_arcs[i] for i in present)
        / total_weight
    )


def rates(counts: Counts, weights: Sequence[float]) -> dict[str, float | None]:
    """Every feature as a density in the paper's units, ready to compare across documents."""
    per_1k_words = 1000 / max(counts.rate_words, 1)
    per_1k_sentences = 1000 / max(counts.sentences, 1)
    dep = standardized_dependency_length(counts, weights)
    unattested = perplexity = None
    if counts.ngram is not None:
        unattested, perplexity = counts.ngram.unattested_per_1k_pairs, counts.ngram.perplexity
    return {
        "object_relatives_with_relativizer_per_1k_words": round(
            counts.orc_with_relativizer * per_1k_words, 3
        ),
        "object_relatives_without_relativizer_per_1k_words": round(
            counts.orc_without_relativizer * per_1k_words, 3
        ),
        "denominal_verbs_per_1k_sentences": None
        if counts.denominal_verbs is None
        else round(counts.denominal_verbs * per_1k_sentences, 2),
        "inanimate_animate_pairs_per_1k_sentences": None
        if counts.inanimate_animate_pairs is None
        else round(counts.inanimate_animate_pairs * per_1k_sentences, 2),
        "dependency_length": None if dep is None else round(dep, 3),
        "stacked_noun_compounds_per_1k_words": round(
            counts.stacked_noun_compounds * per_1k_words, 3
        ),
        "mean_word_surprisal": round(counts.surprisal_total / max(counts.surprisal_tokens, 1), 3),
        "unattested_pairs_per_1k_pairs": _rounded(unattested, 1),
        "trigram_perplexity": _rounded(perplexity, 1),
    }


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def load_baseline(path: Path = BASELINE) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_ngrams(baseline: Mapping[str, Any], baseline_path: Path = BASELINE) -> NgramModel | None:
    """The n-gram reference the baseline was scored against, from the baseline's folder.

    Returns None, after saying how to build it, when the file is not there.
    """
    reference = baseline["corpus"].get("ngram_reference")
    if reference is None:
        return None
    path = baseline_path.with_name(reference["file"])
    if not path.exists():
        print(
            f"warning: no n-gram reference at {path}, so the n-gram features are skipped. It "
            f"holds {reference['source']}; examples/complexity_measures/README.md says how to "
            "build it.",
            file=sys.stderr,
        )
        return None
    model = NgramModel.load(path)
    if model.info != {k: v for k, v in reference.items() if k != "file"}:
        print(f"warning: {path} is not the reference the baseline used", file=sys.stderr)
        return None
    return model


DECIDER_RATES = ("denominal_verbs_per_1k_sentences", "inanimate_animate_pairs_per_1k_sentences")
"""The rates the decider answers. They are compared with a baseline only when the baseline's
decider features were scored with the same model."""


def decider_differs(model: str | None, baseline: Mapping[str, Any]) -> bool:
    """Whether the run's decider is not the model the baseline's decider features came from."""
    built_with = baseline["corpus"].get("decider_model")
    return model is not None and built_with is not None and model != built_with


def warn_if_decider_differs(model: str | None, baseline: Mapping[str, Any]) -> None:
    if decider_differs(model, baseline):
        print(
            f"warning: the decider is {model}, but the baseline's decider features were scored "
            f"with {baseline['corpus']['decider_model']}, so the comparison leaves them out",
            file=sys.stderr,
        )


def warn_if_parser_differs(spacy_model: str, baseline: Mapping[str, Any]) -> None:
    """Rates from two parsers are not comparable, so say so when they differ."""
    built_with = baseline["corpus"]["spacy_model"]
    if spacy_model != built_with:
        print(
            f"warning: parsing with {spacy_model}, but the baseline was built with {built_with}",
            file=sys.stderr,
        )


def compare(doc_rates: Mapping[str, float | None], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Place each rate within the human documents' distribution.

    `z` is standard deviations from the human mean. `percentile` is the share of human
    documents below the value, counting ties as half. `rank_z` turns that rank into standard
    normal units, so it stays within about ±2.65 for 121 documents: a feature where most human
    documents score 0 cannot swamp the rest the way its `z` can. `relative_difficulty` averages
    `rank_z` over every rate in `DIFFICULTY_RATES` both sides have: 0 is a typical human
    document, and higher is harder to read.
    """
    features: dict[str, dict[str, float]] = {}
    for name in DIFFICULTY_RATES:
        value = doc_rates.get(name)
        human = baseline["features"].get(name)
        if value is None or human is None:
            continue
        values = human["values"]
        mean, sd = statistics.fmean(values), statistics.stdev(values)
        below = bisect.bisect_left(values, value)
        rank = below + (bisect.bisect_right(values, value) - below) / 2
        features[name] = {
            "value": value,
            "human_mean": round(mean, 3),
            "human_sd": round(sd, 3),
            "z": round((value - mean) / sd, 2) if sd else 0.0,
            "percentile": round(100 * rank / len(values), 1),
            "rank_z": round(statistics.NormalDist().inv_cdf((rank + 0.5) / (len(values) + 1)), 2),
        }
    return {
        "features": features,
        "relative_difficulty": (
            round(statistics.fmean(f["rank_z"] for f in features.values()), 2) if features else None
        ),
    }


def reading_load(counts: Counts, weights: Mapping[str, float] = LOAD_WEIGHTS) -> float:
    """Weighted sum of per-feature hits. Features the run skipped count as zero."""
    return sum(weights[name] * (getattr(counts, name) or 0) for name in weights)


def overall_difficulty(flesch: float, load_per_100_words: float) -> float:
    """Combine Flesch and weighted load into one 0-10 difficulty score (higher = harder).

    Flesch contributes `(100 - flesch) / 10`, clamped to 0-10: a Flesch of 100 is easiest,
    a Flesch of 0 is hardest. Load contributes `load_per_100_words / 3`, clamped to 0-10:
    a load of 30 per 100 words saturates. The two halves are averaged.
    """
    flesch_part = max(0.0, min(10.0, (100.0 - flesch) / 10.0))
    load_part = max(0.0, min(10.0, load_per_100_words / 3.0))
    return (flesch_part + load_part) / 2.0


def report(
    counts: Counts,
    baseline: Mapping[str, Any] | None = None,
    weights: Mapping[str, float] = LOAD_WEIGHTS,
) -> dict[str, Any]:
    baseline = baseline if baseline is not None else load_baseline()
    doc_rates = rates(counts, baseline["dependency_length_bin_weights"])
    words = max(counts.words, 1)
    load = reading_load(counts, weights)
    flesch = flesch_reading_ease(counts.words, counts.sentences, counts.syllables)
    skip = DECIDER_RATES if decider_differs(counts.decider_model, baseline) else ()
    comparison = compare({k: v for k, v in doc_rates.items() if k not in skip}, baseline)
    return {
        "size": {
            "tokens": counts.tokens,
            "sentences": counts.sentences,
            "words": counts.rate_words,
        },
        "totals": {
            "object_relatives_with_relativizer": counts.orc_with_relativizer,
            "object_relatives_without_relativizer": counts.orc_without_relativizer,
            "stacked_noun_compounds": counts.stacked_noun_compounds,
            "long_dep_tokens": counts.long_dep_tokens,
            "rare_word_tokens": counts.rare_word_tokens,
            "denominal_verbs": counts.denominal_verbs,
            "inanimate_animate_pairs": counts.inanimate_animate_pairs,
            "word_pairs": None if counts.ngram is None else counts.ngram.pairs,
            "unattested_pairs": None if counts.ngram is None else counts.ngram.unattested_pairs,
        },
        "rates": doc_rates,
        "human_baseline": baseline["corpus"],
        "human_comparison": comparison["features"],
        "relative_difficulty": comparison["relative_difficulty"],
        "short_document": counts.rate_words < MIN_WORDS,
        "flesch_reading_ease": round(flesch, 2),
        "reading_load": round(load, 2),
        "reading_load_per_100_words": round(100 * load / words, 2),
        "overall_difficulty": round(overall_difficulty(flesch, 100 * load / words), 2),
    }


# --------------------------------------------------------------------------- cli


def add_decider_args(parser: argparse.ArgumentParser) -> None:
    """The options that choose how the decider questions are answered."""
    g = parser.add_argument_group("decider")
    g.add_argument("--no-decider", action="store_true", help="skip the decider checks")
    g.add_argument(
        "--lambda-url",
        default=os.environ.get("STRANDS_DECIDER_LAMBDA_URL"),
        help="the Function URL of a deploy/lambda stack, called with SigV4 "
        "(default: $STRANDS_DECIDER_LAMBDA_URL)",
    )
    g.add_argument(
        "--decider-url", help="a running `strands-decider serve`, such as http://127.0.0.1:8099"
    )
    g.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="requests at once to --lambda-url or --decider-url (default 8)",
    )
    g.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"the decider model: what `ask` loads, or what --decider-url serves, which picks "
        f"the cutoffs. A Lambda stack names its own. Default {DEFAULT_MODEL}; pass {E4B} to "
        "opt in to E4B",
    )
    g.add_argument("--device", help="passed to `strands-decider ask --device`")


def pick_decider(args: argparse.Namespace) -> HttpDecider | AskDecider | None:
    """`--no-decider`, then `--lambda-url`, then `--decider-url`, else `strands-decider ask`."""
    if args.no_decider:
        return None
    if args.lambda_url:
        decider = LambdaDecider(args.lambda_url, args.concurrency)
        decider.wait_until_healthy()
        return decider
    if args.decider_url:
        return HttpDecider(args.decider_url, concurrency=args.concurrency, model=args.model)
    return AskDecider(args.model, args.device)


def format_paragraphs(doc: Doc) -> str:
    """Each paragraph of `doc` that has a flag, the one with the most reading load first, with
    its share of the page's load, its flags and its rare words. Without the decider checks."""
    scored = [(p, measure_paragraph(doc, p)) for p in paragraphs(doc)]
    total = sum(reading_load(counts) for _, counts in scored) or 1.0
    flagged = sorted((pc for pc in scored if pc[1].flags), key=lambda pc: -reading_load(pc[1]))
    lines = [
        f"--- paragraphs with flags, most reading load first ({len(flagged)} of {len(scored)}) ---"
    ]
    for n, (paragraph, counts) in enumerate(flagged, 1):
        load = reading_load(counts)
        lines += [
            "",
            f"[{n}] {counts.rate_words} words, load {load:.1f}, "
            f"{100 * load / total:.0f}% of the page's load",
            " ".join(paragraph.text.split()),
        ]
        by_sentence: dict[str, list[str]] = {}
        for f in counts.flags:
            by_sentence.setdefault(f.sentence, []).append(f"{f.kind}: {f.detail}")
        for sentence, reasons in by_sentence.items():
            words = sentence.split()
            start = " ".join(words[:8]) + (" …" if len(words) > 8 else "")
            lines.append(f'  - "{start}": {"; ".join(reasons)}')
        rare = sorted({w.lower() for w in counts.hits.get("rare_word", [])})
        if rare:
            lines.append(f"  rare words: {', '.join(rare)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("document", type=Path, help="the text or markdown file to score")
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help=f"spaCy model name; the baseline was built with {SPACY_MODEL} (more accurate, heavier)",
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="human baseline JSON")
    parser.add_argument("--show-hits", action="store_true", help="print each flagged sentence")
    parser.add_argument(
        "--by-paragraph",
        action="store_true",
        help="print each paragraph that has a flag, the one with the most reading load first, "
        "and the rare words",
    )
    add_decider_args(parser)
    args = parser.parse_args(argv)
    decider = pick_decider(args)

    nlp = load_nlp(args.spacy_model)
    baseline = load_baseline(args.baseline)
    warn_if_parser_differs(args.spacy_model, baseline)
    warn_if_decider_differs(decider and decider.model, baseline)
    doc = parse(nlp, args.document.read_text())
    counts = measure(
        doc,
        decider,
        noun_lemmas=frozenset(baseline["noun_lemmas"].split()),
        ngrams=load_ngrams(baseline, args.baseline),
    )
    print(json.dumps(report(counts, baseline), indent=2))

    if args.show_hits:
        by_sentence: dict[str, list[str]] = {}
        for f in counts.flags:
            by_sentence.setdefault(f.sentence, []).append(f"{f.kind}: {f.detail}")
        print(f"\n--- flagged sentences ({len(by_sentence)}) ---")
        for sentence, reasons in by_sentence.items():
            print(f"\n{sentence}\n  => {'; '.join(reasons)}")
    if args.by_paragraph:
        print(f"\n{format_paragraphs(doc)}")
    if args.show_hits or args.by_paragraph:
        rare = sorted({w.lower() for w in counts.hits.get("rare_word", [])})
        print(f"\n--- rare words ({len(rare)}) ---\n{', '.join(rare)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
