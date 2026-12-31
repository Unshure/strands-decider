# Measure cognitive complexity with a decider

**Experimental.** Written to be read rather than deployed.

This folder holds the scorer (`measure.py`), a PR review CLI built on it (`review_pr.py`), the
eval set, the sample text and the proposal for a GitHub workflow. The file-type extractors and
the GitHub helpers that `review_pr.py` uses live in the
[`deslopping-text` skill](../../skills/deslopping-text/SKILL.md), in
`skills/deslopping-text/scripts/`. For what each flag means and how to fix it, see
[flags.md](flags.md); for the fields of both reports, see [reports.md](reports.md).

`measure.py` scores a text on six psycholinguistic complexity features from
[Clark, Martin & Mahowald (2026), *Why is AI-generated language so hard to understand?*](https://arxiv.org/html/2610.29162v1).
Four come straight from a spaCy parse; two ask a local Strands Decider server a `noul`
question per candidate the parse surfaces.

| Feature | How it is measured |
| --- | --- |
| Mean dependency length | `abs(token.i - token.head.i)` averaged over non-root tokens |
| Object relative clauses | `relcl` verbs whose own subject is not the antecedent |
| Stacked noun compounds | maximal chains of three or more nouns under `compound` |
| Word surprisal | `9 - zipf_frequency` from [`wordfreq`](https://pypi.org/project/wordfreq/) |
| Denominal verbs | every `VERB` candidate asked yes/no by the decider |
| Inanimate subject + animate verb | every `(verb, nsubj)` pair asked yes/no by the decider |

The two decider questions a sentence raises travel in one request, so the sentence is
encoded once and each extra question costs only its own tokens
([designs/inference.md](../../designs/inference.md#asking-many-questions-is-nearly-free)).

## Install

```bash
pip install strands-decider spacy wordfreq
python -m spacy download en_core_web_sm
```

`en_core_web_trf` gives sharper dependency parses at the cost of size and speed; pass
`--spacy-model en_core_web_trf` if you install it.

## Run

```bash
python examples/complexity_measures/measure.py examples/complexity_measures/sample.txt
python examples/complexity_measures/measure.py your_document.txt --show-hits
```

The two decider checks run through `strands-decider ask`, which loads the model on each call
and can take minutes. `--no-decider` skips them and runs only the parse-based checks, in
seconds. `--lambda-url URL` sends them to the Function URL of a
[`deploy/lambda`](../../deploy/lambda/README.md) stack, signed with your AWS credentials (it
needs `pip install botocore`). `--decider-url URL` uses a running `strands-decider serve`.

## What you get

```json
{
  "size": { "tokens": 128, "sentences": 10, "words": 110 },
  "totals": {
    "object_relative_clauses": 2,
    "stacked_noun_compounds": 2,
    "long_dep_tokens": 7,
    "rare_word_tokens": 3,
    "denominal_verbs": 1,
    "inanimate_animate_pairs": 3
  },
  "rates": {
    "mean_dependency_length": 2.83,
    "mean_word_surprisal": 3.14,
    "object_relative_clauses_per_100_sentences": 20.0,
    "stacked_noun_compounds_per_1k_tokens": 15.6,
    "denominal_verbs_per_1k_tokens": 7.8,
    "inanimate_animate_pairs_per_100_sentences": 30.0
  },
  "flesch_reading_ease": 48.2,
  "reading_load": 14.8,
  "reading_load_per_100_words": 13.5
}
```

- **Totals** count absolute hits — shorter docs with the same density finish lower.
- **Rates** are the paper's density metrics; useful within a single document.
- **Flesch Reading Ease** is the classic sentence-length × syllable metric; higher is easier
  (60+ = standard, 30–50 = college, under 30 = hard).
- **Reading load** sums the hits with the weights in `LOAD_WEIGHTS` — tune on your own data.

With `--show-hits` the script also prints each flagged sentence with its reasons, and the
rare words, so you can judge the prompts and thresholds yourself.

## Review a pull request

`review_pr.py` scores the docs and comments a GitHub PR adds or changes:

```bash
python examples/complexity_measures/review_pr.py https://github.com/OWNER/REPO/pull/123
```

It writes `readability-report/report.md` and `report.json`. It reads the PR with the `gh`
CLI and never writes to it.

It scores the PR description, section by section, and the prose in every changed file. Each
file type has its own extractor in `skills/deslopping-text/scripts/extractors/`:

| Module | Files | What it reads |
| --- | --- | --- |
| `python_docs.py` | `.py` | docstrings, `#` comment blocks |
| `c_comments.py` | C, C++, CUDA, Rust, Go, Java, Kotlin, Swift, JS, TS, CSS, proto, and similar | `//` and `/* */` blocks, JSDoc, Rust docs |
| `shell_comments.py` | `.sh` | `#` comment blocks |
| `yaml_comments.py` | `.yml`, GitHub workflows | `#` comment blocks |
| `dockerfile_comments.py` | `Dockerfile` | `#` comment blocks |
| `hash_comments.py` | TOML, INI, Terraform, Ruby, Perl, R, Makefile, CMake, Nix, and similar | `#` comment blocks |
| `dash_comments.py` | SQL, Lua, Haskell | `--` comment blocks |
| `html_comments.py` | HTML, XML, SVG, Vue, Svelte | `<!-- -->` comments |
| `markdown_sections.py` | `.md` | one block per heading |
| `mdx_sections.py` | `.mdx` | one block per heading, without imports, exports and `{expressions}` |
| `plain_text.py` | `.txt`, `.rst`, `.adoc`, `README` | one block per heading |
| `notebook_cells.py` | `.ipynb` | markdown cells, code-cell comments |
| `patch_files.py` | `.patch`, `.diff` | the patch message, and prose in the added lines |
| `fallback.py` | any other text file | the whole file if it is prose, else prose-like comment blocks |

`fallback.py` skips binaries, lockfiles, data files (`.json`, `.csv`) and `LICENSE` files.

Only blocks of at least 25 words (`--min-words`) are checked, so one-line comments are left
out. The decider check runs through `strands-decider ask` by default. `--no-decider` skips it.
To add a file type, write a module with `SUFFIXES`, `NAMES` and `extract(source)`, and add it
to `EXTRACTORS` in `extractors/__init__.py`.

Not read yet:

- **Markdown tables.** They are dropped, even when their cells hold full sentences, such as a
  configuration table with a description column. That prose is not scored.
- **Commit messages.** Only the PR description is read.
- **String literals**, such as error messages and CLI help text.
- **Block comments in Lua (`--[[ ]]`) and Haskell (`{- -}`)**, and `<script>` comments in
  Vue and Svelte files.

## Caveats

- **Not a replication.** The paper uses a trigram KenLM against a matched reference corpus
  for surprisal and standardises dependency length against Wikipedia's sentence-length
  distribution. This script uses unigram surprisal and raw mean arc length. The numbers are
  comparable *within* one text, not across the paper's tables.
- **Prompts and thresholds are illustrative.** The paper's classifier (Jev, a hosted API)
  is not this decider. Tune the `noul` instructions and the `PRESENT = 0.5` cutoff on your
  own labelled sample before trusting counts at scale.
- **Prefilter costs.** Every `VERB` in a sentence turns into a decider question; a
  frequency-based prefilter (lemma more common as a noun than a verb in the reference
  corpus) would cut the request count. The script keeps the prefilter explicit so you can
  see what the parse surfaces.
