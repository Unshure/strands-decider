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
state is read once ([designs/inference.md](../../../designs/inference.md#asking-many-questions-is-nearly-free)).

The report has four sections: `size` (tokens/sentences/words), raw `totals` per feature, the
per-100 / per-1k `rates` the paper reports, **Flesch Reading Ease** (higher = easier), and a
**reading load** score — a weighted sum of absolute hits, with a per-100-words rate. Totals and
Flesch reward shorter and syntactically simpler documents; rates alone do not.

Run it on a file:

    python skills/deslopping-text/scripts/measure.py your_document.md --show-hits

The decider questions run through `strands-decider ask`, which loads the model for each call.
`--no-decider` skips them and runs only the parse-based checks, in seconds. `--lambda-url`
sends them to the Function URL of a `deploy/lambda` stack, signed with your AWS credentials.
`--decider-url` uses a running `strands-decider serve` instead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None


DEFAULT_MODEL = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"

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


def prepare(text: str) -> str:
    """Every preprocessing step, in order: fenced code, inline code, then markdown markers."""
    return strip_markdown(strip_inline_code(strip_fenced_code(text)))


@Language.component("markdown_paragraphs")
def markdown_paragraphs(doc: Doc) -> Doc:
    """Start a sentence after every paragraph break, before the parser picks the rest."""
    for tok in doc[1:]:
        prev = doc[tok.i - 1]
        if prev.is_space and prev.text.count("\n") >= 2 and not tok.is_space:
            tok.is_sent_start = True
    return doc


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


RELATIVIZERS = frozenset("that which who whom whose".split())
"""Relative pronouns. As the clause's subject they stand in for the antecedent."""


def is_object_relative(relcl_verb: Token) -> bool:
    """True when the antecedent of this relcl fills the clause's object slot.

    Heuristic: if the clause verb has its own overt subject, the antecedent must be the
    object. A relative pronoun as the subject is the antecedent itself, so it does not count.
    "the book [that she read]" -> ORC; "the library [that uses SVE]" -> SRC.
    """
    return any(
        child.dep_ in ("nsubj", "nsubjpass") and child.lower_ not in RELATIVIZERS
        for child in relcl_verb.children
    )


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
    """A tiny `urllib` client against a decider server's `/v1/systemone`.

    `judge` sends one request per sentence with every question about it, and runs
    `concurrency` requests at once. A request that fails with a 429 or a 5xx, or times out, is
    retried `RETRIES` times.
    """

    RETRIES = 3
    """Lambda returns 502 and 500 for a while after an environment times out, and 429 when it
    throttles; three retries with a growing wait ride out both."""

    def __init__(
        self, url: str | None = None, timeout: float = 120.0, concurrency: int = 1
    ) -> None:
        url = url or os.environ.get("STRANDS_DECIDER_URL", "http://127.0.0.1:8099")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.concurrency = concurrency

    def _request(self, method: str, path: str, body: bytes | None) -> urllib.request.Request:
        headers = {"content-type": "application/json"} if body is not None else {}
        return urllib.request.Request(
            f"{self.url}/{path}", data=body, headers=headers, method=method
        )

    def _unreachable(self, exc: Exception) -> SystemExit:
        return SystemExit(
            f"no server at {self.url} ({exc}). Start one with:\n"
            "    strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 "
            "--port 8099"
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
        """Call `GET /health` until it answers. After a deploy, the first answer can take
        several minutes while a new environment reads the model files."""
        print(f"checking {self.url}/health", file=sys.stderr)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._call("GET", "health")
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
    flags: list[Flag] = field(default_factory=list)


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


def _compound_chain(tok: Token) -> str:
    """The words of a compound chain headed by `tok`, in text order."""
    chain, stack = [tok], [tok]
    while stack:
        for child in stack.pop().children:
            if child.dep_ == "compound":
                chain.append(child)
                stack.append(child)
    return " ".join(t.text for t in sorted(chain, key=lambda t: t.i))


def measure(
    doc: Doc,
    decider: HttpDecider | AskDecider | None,
    threshold: float = PRESENT,
    ask_inanimate: bool = True,
) -> Counts:
    """Count every feature in `doc`.

    With no `decider`, the two decider checks are skipped. `ask_inanimate=False` skips only the
    inanimate-subject check, for text such as docstrings where "Returns the..." is normal style.
    """
    counts = Counts(tokens=sum(1 for _ in doc), sentences=sum(1 for _ in doc.sents))

    for sent in doc.sents:
        total, edges = dep_length(sent)
        counts.dep_length_total += total
        counts.dep_length_edges += edges

        far: list[Token] = []
        for tok in sent:
            if tok.dep_ != "ROOT" and tok.head is not tok:
                if abs(tok.i - tok.head.i) >= LONG_DEP_ARC:
                    far.append(tok)
            if tok.dep_ == "relcl" and is_object_relative(tok):
                _record(counts, "object_relative", sent.text.strip())
                _flag(counts, "object_relative", sent, f"{tok.head.text} … {tok.text}")
        counts.long_dep_tokens += len(far)
        if len(far) >= LONG_DEP_FLAG:
            words = [t for t in far if not t.is_punct]
            pairs = ", ".join(f"{t.text} -> {t.head.text}" for t in words)
            if len(words) < len(far):
                pairs += f", and {len(far) - len(words)} punctuation marks"
            _flag(
                counts, "long_dependency", sent, f"{len(far)} words far from their head ({pairs})"
            )
        for tok in sent:
            if tok.dep_ != "compound" and any(c.dep_ == "compound" for c in tok.children):
                if 1 + _max_compound_depth(tok) >= 3:
                    _record(counts, "stacked_compound", sent.text.strip())
                    _flag(counts, "stacked_compound", sent, _compound_chain(tok))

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
                    _record(counts, "rare_word", tok.text)

    counts.object_relative_clauses = count_object_relative_clauses(doc)
    counts.stacked_noun_compounds = count_stacked_compounds(doc)
    if decider is not None:
        found = candidates(doc, ask_inanimate)
        apply_answers(counts, found, decider.judge(found), threshold)
    return counts


@dataclass(frozen=True)
class Candidate:
    """One yes/no question for the decider about one word or pair in one sentence."""

    kind: str  # "denominal" or "inanimate_animate"
    sent: Span
    question: dict[str, Any]
    detail: str
    example: str


def candidates(doc: Doc, ask_inanimate: bool = True) -> list[Candidate]:
    """Every decider question `doc` raises, in text order."""
    found: list[Candidate] = []
    for sent in doc.sents:
        text = sent.text.strip()
        for v in denominal_candidates(sent):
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
    counts: Counts, found: Sequence[Candidate], scores: Sequence[float], threshold: float = PRESENT
) -> None:
    """Record every candidate the decider said yes to, and recount the two decider features."""
    for c, score in zip(found, scores, strict=True):
        if score >= threshold:
            _record(counts, c.kind, c.example)
            _flag(counts, c.kind, c.sent, c.detail)
    counts.denominal_verbs = len(counts.hits.get("denominal", []))
    counts.inanimate_animate_pairs = len(counts.hits.get("inanimate_animate", []))


def reading_load(counts: Counts, weights: Mapping[str, float] = LOAD_WEIGHTS) -> float:
    """Weighted sum of per-feature hits. Larger = more total comprehension work."""
    return sum(weights[name] * getattr(counts, name) for name in weights)


def overall_difficulty(flesch: float, load_per_100_words: float) -> float:
    """Combine Flesch and weighted load into one 0-10 difficulty score (higher = harder).

    Flesch contributes `(100 - flesch) / 10`, clamped to 0-10: a Flesch of 100 is easiest,
    a Flesch of 0 is hardest. Load contributes `load_per_100_words / 3`, clamped to 0-10:
    a load of 30 per 100 words saturates. The two halves are averaged.
    """
    flesch_part = max(0.0, min(10.0, (100.0 - flesch) / 10.0))
    load_part = max(0.0, min(10.0, load_per_100_words / 3.0))
    return (flesch_part + load_part) / 2.0


def report(counts: Counts, weights: Mapping[str, float] = LOAD_WEIGHTS) -> dict[str, Any]:
    tokens = max(counts.tokens, 1)
    sentences = max(counts.sentences, 1)
    edges = max(counts.dep_length_edges, 1)
    surp_tokens = max(counts.surprisal_tokens, 1)
    words = max(counts.words, 1)
    load = reading_load(counts, weights)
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
    g.add_argument("--model", default=DEFAULT_MODEL, help="decider model for `ask`")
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
        return HttpDecider(args.decider_url, concurrency=args.concurrency)
    return AskDecider(args.model, args.device)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("document", type=Path, help="the text or markdown file to score")
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model name (en_core_web_trf is more accurate, heavier)",
    )
    parser.add_argument("--show-hits", action="store_true", help="print each flagged sentence")
    add_decider_args(parser)
    args = parser.parse_args(argv)
    decider = pick_decider(args)

    nlp = load_nlp(args.spacy_model)
    doc = nlp(prepare(args.document.read_text()))
    counts = measure(doc, decider)
    print(json.dumps(report(counts), indent=2))

    if args.show_hits:
        by_sentence: dict[str, list[str]] = {}
        for f in counts.flags:
            by_sentence.setdefault(f.sentence, []).append(f"{f.kind}: {f.detail}")
        print(f"\n--- flagged sentences ({len(by_sentence)}) ---")
        for sentence, reasons in by_sentence.items():
            print(f"\n{sentence}\n  => {'; '.join(reasons)}")
        rare = sorted({w.lower() for w in counts.hits.get("rare_word", [])})
        print(f"\n--- rare words ({len(rare)}) ---\n{', '.join(rare)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
