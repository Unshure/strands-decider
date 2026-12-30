"""The paper's two n-gram measures: unattested word pairs and trigram perplexity.

Clark, Martin & Mahowald (2026, Appendix B.2) build one trigram model per reference corpus
(modified Kneser-Ney smoothing, with KenLM) and report unattested pairs per 1,000 pairs and
trigram perplexity. This module implements both from the textbook definitions (Kneser & Ney,
1995; Chen & Goodman, 1998) with numpy, so it needs no compiled tools.

The reference and the scored text go through the same steps: spaCy's English tokenizer and
rule-based sentencizer, lowercased tokens, and each sentence padded as `<s> <s> ... </s>`. A
pair is two adjacent alphabetic tokens in one sentence; it is unattested when the reference
never has it. Perplexity counts every token and `</s>`; a word the reference never saw gets
the share of probability that smoothing sets aside for unseen words.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import spacy

SPECIAL = ("<unk>", "<s>", "</s>")
UNK, BOS, EOS = 0, 1, 2

BITS = 21
"""Bits per token id in a packed n-gram key: up to 2,097,151 distinct tokens."""

MASK = (1 << BITS) - 1

_PIPELINE: Any = None


def _pipeline() -> Any:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = spacy.blank("en")
        _PIPELINE.add_pipe("sentencizer")
        _PIPELINE.max_length = 50_000_000
    return _PIPELINE


def _split(doc: Any, skip: frozenset[int]) -> list[list[str | None]]:
    out: list[list[str | None]] = []
    for sent in doc.sents:
        toks = [None if t.idx in skip else t.lower_ for t in sent if not t.is_space]
        if toks:
            out.append(toks)
    return out


def sentences(text: str, skip: frozenset[int] = frozenset()) -> list[list[str | None]]:
    """Lowercased tokens of each sentence of `text`.

    A token that starts at a character offset in `skip` becomes None, so no pair or trigram
    uses it (`measure.py` passes its inline-code placeholders).
    """
    return _split(_pipeline()(text), skip)


def corpus_sentences(texts: Iterable[str]) -> Iterator[list[str]]:
    """`sentences` over many reference documents."""
    for doc in _pipeline().pipe(texts, batch_size=64):
        for sent in _split(doc, frozenset()):
            yield [t for t in sent if t is not None]


def _pack(*ids: np.ndarray) -> np.ndarray:
    key = ids[0]
    for part in ids[1:]:
        key = (key << BITS) | part
    return key


def mkn_discounts(counts: np.ndarray) -> tuple[float, float, float]:
    """Chen & Goodman's modified Kneser-Ney discounts D1, D2, D3+ from counts of counts."""
    n = [int(np.count_nonzero(counts == k)) for k in (1, 2, 3, 4)]
    y = n[0] / (n[0] + 2 * n[1]) if n[0] + 2 * n[1] else 0.5
    out = []
    for k in (1, 2, 3):
        d = k - (k + 1) * y * n[k] / n[k - 1] if n[k - 1] else 0.5 * k
        out.append(min(max(d, 0.0), float(k)))
    return out[0], out[1], out[2]


def _discount(counts: np.ndarray, d: Sequence[float]) -> np.ndarray:
    return np.select([counts == 0, counts == 1, counts == 2], [0.0, d[0], d[1]], d[2])


def _lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, Any]:
    """Values at `query` in sorted `keys`, 0 where absent, and the found mask."""
    if not len(keys):
        return np.zeros(len(query)), np.zeros(len(query), dtype=bool)
    i = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    found = keys[i] == query
    return np.where(found, values[i], 0), found


@dataclass
class NgramScore:
    pairs: int = 0
    unattested_pairs: int = 0
    predicted_tokens: int = 0
    log_prob: float = 0.0

    @property
    def unattested_per_1k_pairs(self) -> float | None:
        return 1000 * self.unattested_pairs / self.pairs if self.pairs else None

    @property
    def perplexity(self) -> float | None:
        if not self.predicted_tokens:
            return None
        return math.exp(-self.log_prob / self.predicted_tokens)


class NgramModel:
    """An interpolated modified Kneser-Ney trigram model over packed integer keys.

    The top order uses raw counts. Lower orders use continuation counts, the number of
    distinct words seen before an n-gram, except that n-grams starting with `<s>` keep their
    raw counts because nothing can precede them (as KenLM does). `info` records where the
    reference came from.
    """

    def __init__(
        self,
        words: Sequence[str],
        tri_keys: np.ndarray,
        tri_counts: np.ndarray,
        bi_keys: np.ndarray,
        bi_counts: np.ndarray,
        uni_counts: np.ndarray,
        discounts: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.words = list(words)
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.tri_keys, self.tri_counts = tri_keys, tri_counts
        self.bi_keys, self.bi_counts = bi_keys, bi_counts
        self.uni_counts = uni_counts
        self.discounts = discounts
        self.info = info or {}
        self.tri_ctx = self._contexts(tri_keys, tri_counts, discounts[2])
        self.bi_ctx = self._contexts(bi_keys, bi_counts, discounts[1])
        self.uni_total = float(uni_counts.sum())
        self.uni_unseen = float(_discount(uni_counts, discounts[0]).sum()) / (len(self.words) - 1)

    @staticmethod
    def _contexts(
        keys: np.ndarray, counts: np.ndarray, d: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per history: its key, its total count, and the mass its discounts set aside.

        `keys` is sorted, so each history's n-grams sit together and its first one starts
        where the history changes. Finding those starts directly avoids the sorted copies
        `np.unique` makes, which matters for the 12M trigrams of the WikiText reference.
        """
        histories = keys >> BITS
        if not len(histories):
            return histories, np.zeros(0), np.zeros(0)
        start = np.flatnonzero(np.r_[True, histories[1:] != histories[:-1]])
        unique = histories[start]
        del histories
        totals = np.add.reduceat(counts, start).astype(np.float64)
        return unique, totals, np.add.reduceat(_discount(counts, d), start)

    @classmethod
    def build(
        cls, sents: Iterable[Sequence[str]], info: dict[str, Any] | None = None
    ) -> NgramModel:
        ids: dict[str, int] = {w: i for i, w in enumerate(SPECIAL)}
        chunks: list[np.ndarray] = []
        pending: list[np.ndarray] = []
        for sent in sents:
            seq = np.fromiter((ids.setdefault(t, len(ids)) for t in sent), np.int64, len(sent))
            seq = np.concatenate(([BOS, BOS], seq, [EOS]))
            pending.append(_pack(seq[:-2], seq[1:-1], seq[2:]))
            if len(pending) == 10_000:  # fewer, larger arrays keep the list's overhead small
                chunks.append(np.concatenate(pending))
                pending = []
        keys = np.concatenate(chunks + pending) if chunks or pending else np.zeros(0, np.int64)
        tri_keys, tri_counts = np.unique(keys, return_counts=True)
        del keys
        if len(ids) > MASK:
            raise ValueError(f"{len(ids)} distinct tokens do not fit in {BITS}-bit ids")

        # Bigram continuation counts: distinct words before each (b, c) ...
        bi_keys, bi_counts = np.unique(tri_keys & ((1 << 2 * BITS) - 1), return_counts=True)
        # ... except (<s>, c), which keeps the raw count of (<s>, <s>, c).
        starts = (bi_keys >> BITS) == BOS
        bi_counts[starts] = tri_counts[
            np.searchsorted(tri_keys, (BOS << 2 * BITS) | bi_keys[starts])
        ]
        # Unigram continuation counts: distinct words before each c.
        uni_counts = np.bincount(bi_keys & MASK, minlength=len(ids))

        discounts = np.array(
            [
                mkn_discounts(uni_counts[uni_counts > 0]),
                mkn_discounts(bi_counts),
                mkn_discounts(tri_counts),
            ]
        )
        words = sorted(ids, key=ids.__getitem__)
        return cls(words, tri_keys, tri_counts, bi_keys, bi_counts, uni_counts, discounts, info)

    # ------------------------------------------------------------------- probabilities

    @staticmethod
    def _interpolate(
        level: tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]],
        d: Sequence[float],
        history: np.ndarray,
        word: np.ndarray,
        lower: np.ndarray,
    ) -> np.ndarray:
        keys, counts, (ctx_keys, ctx_totals, ctx_set_aside) = level
        count, _ = _lookup(keys, counts, (history << BITS) | word)
        total, seen = _lookup(ctx_keys, ctx_totals, history)
        set_aside, _ = _lookup(ctx_keys, ctx_set_aside, history)
        total = np.where(seen, total, 1.0)
        own = np.maximum(count - _discount(count, d), 0.0) / total
        return np.where(seen, own + set_aside / total * lower, lower)

    def log_prob(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Natural-log probability of each word `c` after the history `a b` (token ids)."""
        uni = self.uni_counts[c]
        p = (np.maximum(uni - _discount(uni, self.discounts[0]), 0.0) + self.uni_unseen) / (
            self.uni_total
        )
        p = self._interpolate(
            (self.bi_keys, self.bi_counts, self.bi_ctx), self.discounts[1], b, c, p
        )
        p = self._interpolate(
            (self.tri_keys, self.tri_counts, self.tri_ctx),
            self.discounts[2],
            (a << BITS) | b,
            c,
            p,
        )
        return np.log(p)

    def score(self, sents: Sequence[Sequence[str | None]]) -> NgramScore:
        """Unattested pairs and log probability over `sents` (see `sentences`)."""
        result = NgramScore()
        for sent in sents:
            ids = np.array([-1 if t is None else self.ids.get(t, UNK) for t in sent], np.int64)
            seq = np.concatenate(([BOS, BOS], ids, [EOS]))
            a, b, c = seq[:-2], seq[1:-1], seq[2:]
            ok = (a >= 0) & (b >= 0) & (c >= 0)
            result.log_prob += float(self.log_prob(a[ok], b[ok], c[ok]).sum())
            result.predicted_tokens += int(ok.sum())

            alpha = np.array([t is not None and t.isalpha() for t in sent], dtype=bool)
            both = alpha[:-1] & alpha[1:]
            if both.any():
                pairs = _pack(ids[:-1], ids[1:])[both]
                _, attested = _lookup(self.bi_keys, self.bi_keys, pairs)
                result.pairs += len(pairs)
                result.unattested_pairs += int((~attested).sum())
        return result

    # ------------------------------------------------------------------- storage

    def save(self, path: Path) -> None:
        """Write the model as compressed numpy arrays, sorted keys stored as gaps."""
        np.savez_compressed(
            path,
            words=np.frombuffer("\n".join(self.words).encode(), dtype=np.uint8),
            info=np.frombuffer(json.dumps(self.info).encode(), dtype=np.uint8),
            tri_gaps=np.diff(self.tri_keys, prepend=0),
            tri_counts=self.tri_counts.astype(np.uint32),
            bi_gaps=np.diff(self.bi_keys, prepend=0),
            bi_counts=self.bi_counts.astype(np.uint32),
            uni_counts=self.uni_counts.astype(np.uint32),
            discounts=self.discounts,
        )

    @classmethod
    def load(cls, path: Path) -> NgramModel:
        with np.load(path) as f:
            return cls(
                f["words"].tobytes().decode().split("\n"),
                np.cumsum(f["tri_gaps"]),
                f["tri_counts"].astype(np.int64),
                np.cumsum(f["bi_gaps"]),
                f["bi_counts"].astype(np.int64),
                f["uni_counts"].astype(np.int64),
                f["discounts"],
                json.loads(f["info"].tobytes().decode()),
            )
