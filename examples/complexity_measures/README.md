# Measure cognitive complexity with a decider

**Experimental.** Written to be read rather than deployed.

`measure.py` scores a text on six psycholinguistic complexity features from
[Clark, Martin & Mahowald (2026), *Why is AI-generated language so hard to understand?*](https://arxiv.org/html/2610.29162v1),
and places each one against human writing. Four come straight from a spaCy parse; two ask a
local Strands Decider server a `noul` question per candidate the parse surfaces.

| Feature | How it is measured | Unit |
| --- | --- | --- |
| Object relatives with a relativizer | `relcl` clauses whose antecedent is the object, with `that`/`which`/`whom` | per 1k words |
| Object relatives without a relativizer | the same, with no relativizer ("the bug the test missed") | per 1k words |
| Dependency length | the paper's length-standardized mean arc length (Appendix B.3) | words |
| Stacked noun compounds | `compound` chains holding three or more common nouns | per 1k words |
| Word surprisal | `9 - zipf_frequency` from [`wordfreq`](https://pypi.org/project/wordfreq/) | mean per word |
| Denominal verbs | every `VERB` candidate asked yes/no by the decider | per 1k sentences |
| Inanimate subject + animate verb | every `(verb, nsubj)` pair asked yes/no by the decider | per 1k sentences |

Dependency length bins sentences by word count (1–5, 6–10, 11–15, 16–20, 21–30; longer ones
are left out), takes each bin's mean arc length, and weights the bins by the share of arcs
each holds in the human corpus. Word surprisal is this example's unigram stand-in for the
paper's n-gram measures.

The two decider questions a sentence raises travel in one request, so the sentence is
encoded once and each extra question costs only its own tokens
([designs/inference.md](../../designs/inference.md#asking-many-questions-is-nearly-free)).

## Install

```bash
pip install strands-decider spacy wordfreq
python -m spacy download en_core_web_sm
```

`en_core_web_trf` gives sharper dependency parses at the cost of size and speed; pass
`--spacy-model en_core_web_trf` if you install it. A baseline built with one model should be
compared with documents parsed by the same model.

## Run

```bash
strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8099
python examples/complexity_measures/measure.py                       # scores sample.txt
python examples/complexity_measures/measure.py your_document.txt --show-hits
python examples/complexity_measures/measure.py your_document.txt --no-decider  # parse-only
```

`STRANDS_DECIDER_URL` overrides the endpoint (default `http://127.0.0.1:8099`).

## The human baseline

`baselines/wikitext103.json` holds 121 Wikipedia articles from the test and validation splits
of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (Good and Featured
articles, released 2016, 385k words), parsed with `en_core_web_sm`. It stores the
dependency-length bin weights and every article's rates. Rebuild it, or build one for your
own genre from human-written files, with `baseline.py`:

```bash
pip install pyarrow
python examples/complexity_measures/baseline.py
python examples/complexity_measures/baseline.py docs/*.md --name design-docs \
    --out examples/complexity_measures/baselines/design-docs.json
python examples/complexity_measures/measure.py your_document.txt \
    --baseline examples/complexity_measures/baselines/design-docs.json
```

The shipped baseline has no decider features: scoring them on the corpus takes one decider
request per sentence (about 17,000). Pass `--decider` to `baseline.py` with a server running
to add them.

Its means sit near the Wikipedia lines of the paper's Figure 5: object relatives with a
relativizer 0.37 per 1k words (paper about 0.3), stacked nouns 1.6 (about 2), dependency length
2.25 (about 2.3, with `en_core_web_trf`). Object relatives without a relativizer come out
higher, 0.82 against about 0.35; the rule also counts gaps in intransitive clauses ("the year
she left").

## What you get

Parse-only output for `sample.txt`, trimmed:

```json
{
  "size": { "tokens": 138, "sentences": 10, "words": 115 },
  "rates": {
    "object_relatives_with_relativizer_per_1k_words": 0.0,
    "object_relatives_without_relativizer_per_1k_words": 17.391,
    "denominal_verbs_per_1k_sentences": null,
    "inanimate_animate_pairs_per_1k_sentences": null,
    "dependency_length": 1.953,
    "stacked_noun_compounds_per_1k_words": 34.783,
    "mean_word_surprisal": 3.92
  },
  "human_comparison": {
    "stacked_noun_compounds_per_1k_words": {
      "value": 34.783, "human_mean": 1.635, "human_sd": 1.424, "z": 23.27, "percentile": 100.0
    }
  },
  "distance_from_human": 8.08,
  "short_document": true,
  "flesch_reading_ease": 7.57,
  "reading_load": 24.6,
  "reading_load_per_100_words": 21.39,
  "overall_difficulty": 8.19
}
```

- **Totals** (not shown) count absolute hits — shorter docs with the same density finish lower.
- **Rates** are the paper's densities, comparable across documents of any length.
- **`human_comparison`** places each rate in the human corpus: `z` is standard deviations from
  the human mean, `percentile` the share of human documents at or below it.
- **`distance_from_human`** averages the `z` values, signed so that positive is the direction
  the paper finds LLM text moves (fewer object relatives *with* a relativizer, more of
  everything else). 0 is a typical human document.
- **`short_document`** is true under 200 words, where a few hits swing every rate.
- **Flesch Reading Ease**, **reading load** and **`overall_difficulty`** are this example's own
  additions, not the paper's. Reading load sums hits with the hand-picked weights in
  `LOAD_WEIGHTS`.

With `--show-hits` the script also prints each flagged sentence with the candidate that
raised the flag, so you can judge the rules, the prompt and the threshold yourself.

## Caveats

- **Not a replication.** The paper uses trigram KenLM models against matched reference corpora
  for its n-gram measures and `en_core_web_trf` for parsing. This script uses unigram
  surprisal and `en_core_web_sm` by default.
- **Match the genre.** Wikipedia is the paper's reference for dependency length, but other
  genres differ: in the paper, chat has a fifth of Wikipedia's stacked nouns. Build a baseline
  from human writing of the genre you score, from before 2023 where you can.
- **Prompts and thresholds are illustrative.** The paper's classifier (Jev, a hosted API)
  is not this decider. Tune the `noul` instructions and the `PRESENT = 0.5` cutoff on your
  own labelled sample before trusting counts at scale.
- **Prefilter costs.** Every `VERB` in a sentence turns into a decider question; a
  frequency-based prefilter (lemma more common as a noun than a verb in the reference
  corpus) would cut the request count. The script keeps the prefilter explicit so you can
  see what the parse surfaces.
