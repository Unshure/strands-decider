# Measure cognitive complexity with a decider

**Experimental.** Written to be read rather than deployed.

The code lives in the [`deslopping-text` skill](../../skills/deslopping-text/SKILL.md), in
`skills/deslopping-text/scripts/`, so an agent can run it from the skill: `measure.py`,
`ngrams.py` and the human baselines in `baselines/`, one of Wikipedia articles and one of
software docs. This folder holds `baseline.py`, which builds them, `docs_corpus.py`, which
fetches the docs, the eval set, the sample text and the proposal for a GitHub workflow.

`measure.py` scores a text on eight psycholinguistic complexity features from
[Clark, Martin & Mahowald (2026), *Why is AI-generated language so hard to understand?*](https://arxiv.org/html/2610.29162v1),
and places each one against human writing. Four come straight from a spaCy parse, two from a
trigram model of human text (`ngrams.py`), and two ask a local Strands Decider server a `noul`
question per candidate the parse surfaces.

| Feature | Example (counted part in bold) | Why it is harder to read (studies the paper cites) | How it is measured | Unit |
| --- | --- | --- | --- | --- |
| Object relatives with a relativizer | "The book **that she read** was long." | harder than a subject relative (Staub 2010) | `relcl` clauses whose antecedent is the object, with `that`/`which`/`whom` | per 1k words |
| Object relatives without a relativizer | "This is the bug **the test missed**." | the same, without the optional "that" that spreads the information out (Levy & Jaeger 2007) | the same, with no relativizer | per 1k words |
| Dependency length | "The **report** that the team wrote last week **was** late." | long dependencies strain working memory (Gibson 1998; Grodner & Gibson 2005) | the paper's length-standardized mean arc length (Appendix B.3): words between linked words | words |
| Stacked noun compounds | "The **cache eviction policy** failed." | a stack can be bracketed more than one way, which disrupts reading (Staub et al. 2007; Cohen & Staub 2014) | `compound` chains holding three or more common nouns | per 1k words |
| Unattested pairs | "a reader-**patience budget**" | unpredictable words are read more slowly (Levy 2008; Smith & Levy 2013) | adjacent word pairs the reference text never has | per 1k pairs |
| Trigram perplexity | "You should **footnote** it." scores higher than "You should mention it." | the same | how surprised a modified Kneser-Ney trigram model of the reference text is, per token | perplexity |
| Denominal verbs | "We **gated** the rollout and **keyed** the dashboard by region." | a noun used as a verb makes the reader re-check the parse (Thierry et al. 2008) | verbs whose lemma the human corpus uses mostly as a noun, asked yes/no by the decider | per 1k sentences |
| Inanimate subject + animate verb | "**The function swallows** the error." | readers use animacy to parse, and a mismatch can trigger a re-analysis (Trueswell et al. 1994; Kim & Osterhout 2005) | active verbs whose subject is a common noun, "it"/"this", inline code or a product name, asked yes/no by the decider | per 1k sentences |

A higher value of any feature makes text harder to read. The target is not zero: human writers
use all of them, so a document stands out only when it uses more than human writing does (see
[The human baseline](#the-human-baseline)). `relative_difficulty` averages where the document
falls among the human documents, so a higher score always means harder to read. The paper
finds that frontier models use more of most of these than people do, but fewer object
relatives with a relativizer, since they tend to drop the optional "that".

Inline code becomes the placeholder noun `code`, so the sentence still parses, and word counts
skip it, as the paper's do. `measure.py` also drops markdown heading, list and quote markers
and bold, and starts a sentence at each such block and after each blank line. `baseline.py`
parses its documents without those two markdown steps.

Dependency length bins sentences by word count (1–5, 6–10, 11–15, 16–20, 21–30; longer ones
are left out), takes each bin's mean arc length, and weights the bins by the share of arcs
each holds in the human corpus.

The two n-gram measures compare the text with a reference of human writing, as the paper's
Appendix B.2 does with KenLM. `ngrams.py` reimplements interpolated modified Kneser-Ney
smoothing (Chen & Goodman, 1998) in numpy, so nothing needs compiling. The reference and the
scored text both go through spaCy's English tokenizer and rule-based sentencizer, lowercased.
A pair is two adjacent alphabetic tokens in one sentence; perplexity counts every token and
each sentence end. The report also gives `mean_word_surprisal`, a unigram score from
[`wordfreq`](https://pypi.org/project/wordfreq/), but `relative_difficulty` leaves it out.

The two decider questions a sentence raises travel in one request, so the sentence is
encoded once and each extra question costs only its own tokens
([designs/inference.md](../../designs/inference.md#asking-many-questions-is-nearly-free)).

## Install

```bash
pip install strands-decider spacy wordfreq
python -m spacy download en_core_web_trf
python -m spacy download en_core_web_sm
```

The shipped baseline was parsed with `en_core_web_trf`, the one the paper used, and
`baseline.py`, `eval/run_eval.py` and `eval/human_vs_ai.py` default to it. It needs a torch
that still has `torch.jit.script`: it loads with torch 2.8.0 and fails with 2.16.0. Rates from
two parsers are not comparable, so the scripts warn when a document's parser differs from the
baseline's. `measure.py` defaults to `en_core_web_sm`, the light parser the skill installs:
pass `--spacy-model en_core_web_trf` to compare a document with the shipped baseline, or build
a baseline with `en_core_web_sm`.

## Run

```bash
python skills/deslopping-text/scripts/measure.py examples/complexity_measures/sample.txt
python skills/deslopping-text/scripts/measure.py your_document.txt --show-hits
python skills/deslopping-text/scripts/measure.py your_document.txt --no-decider  # parse-only
```

The two decider checks run through `strands-decider ask`, which loads the model on each call
and can take minutes. `--no-decider` skips them and runs only the parse-based checks, in
seconds. `--lambda-url URL` sends them to the Function URL of a
[`deploy/lambda`](../../deploy/lambda/README.md) stack, signed with your AWS credentials (it
needs `pip install botocore`). `--decider-url URL` uses a running `strands-decider serve`.

The decider is `StrandsAgents/strands-decider-E2B-gemma4-v2-2611`, the model the maintainers'
Lambda stack serves, unless you opt in to E4B with
`--model StrandsAgents/strands-decider-E4B-gemma4-v2-2611`. The model picks the cutoffs
(`CUTOFFS` in `measure.py`): E2B counts a noun used as a verb at 0.2 and leaves the
inanimate-subject check out, because it judges that question no better than chance (ROC AUC
0.49). E4B runs both checks at 0.5. A Lambda stack names its model on `/health`, which sets the
cutoffs; for `ask` and `--decider-url`, `--model` does. The Wikipedia baseline's decider
features were scored with E4B, so an E2B run leaves those two features out of the comparison.
To skip the load on every call, serve the model once with
`strands-decider serve StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --port 8099` and pass
`--decider-url http://127.0.0.1:8099`.

To have an agent run the score, fix and rescore loop, point it at
[`skills/deslopping-text/SKILL.md`](../../skills/deslopping-text/SKILL.md).

## The human baseline

`skills/deslopping-text/scripts/baselines/wikitext103.json` holds 121 Wikipedia articles from
the test and validation splits of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext)
(Good and Featured articles, released 2016, 385k words), parsed with `en_core_web_trf`. It stores the
dependency-length bin weights, every article's rates, and the 6,895 lemmas the corpus uses more
often as a noun than as a verb (the denominal-verb prefilter). Rebuild it, or build one for
your own genre from human-written files, with `baseline.py` (81 seconds on an M4 Pro):

```bash
pip install pyarrow
python examples/complexity_measures/baseline.py --build-ngrams   # once, see below
python examples/complexity_measures/baseline.py
python examples/complexity_measures/baseline.py docs/*.md --name design-docs --no-ngrams \
    --out skills/deslopping-text/scripts/baselines/design-docs.json
python skills/deslopping-text/scripts/measure.py your_document.txt \
    --baseline skills/deslopping-text/scripts/baselines/design-docs.json
```

**The n-gram reference** is built locally rather than shipped (48 MB): `--build-ngrams` counts
the first 20M words of WikiText-103's training split into
`skills/deslopping-text/scripts/baselines/wikitext103-ngrams.npz`.
It skips training articles titled like a baseline article, because the training split repeats
one of them ("The Hustler ( film )"): against a reference that held it, that article had no
unattested pairs at all. The build downloads one 157 MB file into
`~/.cache/strands-decider/wikitext` and takes about a minute. The baseline records which
reference it was scored against, and `measure.py` skips the n-gram features, with a warning,
when that file is missing or different. Another genre needs its own reference, which this
example does not build yet, so `--no-ngrams` leaves the two features out.

The paper does not give the size of its references. The size matters: the bigger the
reference, the more pairs it has seen. Against the baseline articles, measured with a quick
regex tokenizer:

| Reference (WikiText-103 train) | Unattested pairs, mean of the baseline articles | Middle 80% of articles |
| --- | --- | --- |
| 0.5M words | 408 per 1k pairs | 342 to 464 |
| 2M words | 306 | 245 to 363 |
| 8M words | 205 | 145 to 261 |
| 20M words | 153 | 97 to 212 |

With the shipped tokenizer, the 121 baseline articles average 156 unattested pairs per 1k pairs
against the 20M-word reference (middle 80%: 101 to 212) and a trigram perplexity of 245
(118 to 337). The paper's student essays come out at about 15 per 1k pairs against its
Wikipedia reference, so its reference is probably far bigger than 20M words, and these values
are not comparable with its Figure 5.

The shipped baseline includes the decider features, scored with
`StrandsAgents/strands-decider-E4B-gemma4-v2-2611` on MPS: one request per sentence with a
candidate. `baseline.py` leaves them out unless you pass `--decider` with a server running,
and `--model` names the server's model (E2B by default), which picks the cutoffs and is
recorded as the baseline's `decider_model`. An earlier E2B run of the same corpus took 54
minutes on an M4 Pro; E4B is slower.

After a change to the parse features only, rebuild without the decider and copy the two
decider columns from the shipped file:

```bash
python examples/complexity_measures/baseline.py \
    --decider-from skills/deslopping-text/scripts/baselines/wikitext103.json
```

It stops if that file scored other documents or used another parser or noun-lemma prefilter.
It cannot tell whether the decider's candidates or questions changed, so rerun with `--decider`
after such a change.

To try a prompt change without the full run, score a fixed random subset:

```bash
python examples/complexity_measures/baseline.py --decider --sample 10 --out /tmp/sample10.json
```

The sample is the same on every run, so two prompt versions are compared on the same text,
and the bin weights and noun-lemma prefilter still come from the whole corpus. Ten articles
(1,864 sentences) took 6 minutes on an M4 Pro, about 80 seconds of it parsing the corpus. Expect
the sample's means to differ from the full run's, most for the rarer features: inanimate
subjects came out 2.7 per 1k sentences on the sample against 5.5 on the full corpus.

The parse-only means sit near the Wikipedia lines of the paper's Figure 5: object relatives
with a relativizer 0.40 per 1k words (paper about 0.3), stacked nouns 1.8 (about 2), dependency
length 2.26 (about 2.3). Object relatives without a relativizer come out higher, 0.64 against
about 0.35. Reduced clauses are not counted when they tell when, how or why ("the year she
left", "by the time the crews passed"), when their verb is "be" ("half the song it is"), or
when the gap is the subject of a clause under the verb ("the forms he posits were provoked").
Of 40 random hits from the earlier rule, these checks drop 8 of the 10 wrong ones, 1 unclear
and none of the right ones. The 31 still counted are 21 direct-object relatives ("the advice
Nero wanted"), 6 with the gap after a preposition ("the world he is living in"), 2 unclear and
2 wrong.

**The baseline's decider features use `E4B-gemma4-v2-2611`**, recorded as its `decider_model`.
The E4B cutoffs were checked by hand-labelling hits from the fixed 10-article `--sample` (1,864
sentences); the full baseline's means are in the last columns:

| Feature | E4B cutoff | Sample: labelled precision | Baseline mean, per 1k sentences | Paper's student essays |
| --- | --- | --- | --- | --- |
| Denominal verbs | 0.5 | 64-68% (50 hits) | 75.8 (4 of 121 articles at 0) | about 40 |
| Inanimate subjects | 0.5 | 1 right, 4 unclear, 0 wrong (all 5 hits) | 5.5 (75 of 121 at 0) | about 15 |

The paper has no Wikipedia line for these two features, so the essay figures are the nearest
human reference, from a different genre.

Precision is given as a range: the low end counts hits labelled unclear as wrong, the high end
as right. The labels come from one reader, not trained annotators, and are not kept in the
repository, since scoring a document does not need them.

- **Denominal verbs.** On 407 WikiText verb uses inside the prefilter, labelled positive from
  Clark & Clark's denominal verbs ([Noun2Verb data](https://github.com/jadeleiyu/noun2verb))
  and negative from NOMLEX nouns made from the same-spelled verb ("an attack"), E4B at 0.5 finds
  53% of denominal uses at 72% precision. Most hits are everyday conversions ("chaired",
  "funded", "bombed"); the wrong ones are verbs that came first ("awarded", "attacked").
- **Inanimate subjects.** The prompt asks whether a thing is given a mind, a body or a will,
  and lists ordinary uses as no's: a thing causing, showing or undergoing something ("rising
  costs pushed prices up", "the table shows the totals") and a group standing for its members.
  None of its examples come from the labelled items. On 104 labelled candidates from
  Wikipedia, the vLLM doc and a dense snippet (12 right, 24 unclear, 68 wrong), it scores ROC
  AUC 0.95, and at 0.5 says yes to 14: 10 right, 3 unclear, 1 wrong. The earlier E4B prompt
  scored 0.89 and needed 0.85 to find 10 right with 10 wrong; E2B scored 0.49. The candidates
  were drawn from earlier prompts' yes answers, so recall is measured only within them, and
  the low Wikipedia rate (5.5 per 1k sentences) may mean real cases are missed.
- **Candidates.** Named people, organizations, places and events are not asked about ("Iraq
  invaded"). Common nouns, "it"/"this"-type pronouns, inline code and untagged or product
  names ("vLLM knows") are.

## The software-docs baseline

Docs are not Wikipedia: they stack more nouns and use more word pairs Wikipedia never has, so
against the Wikipedia baseline a docs page sits above every article on those measures and a
rewrite's gains there do not register. `skills/deslopping-text/scripts/baselines/docs.json`
places a page among 524 pages of human-written software docs instead:

```bash
python skills/deslopping-text/scripts/measure.py page.md --no-decider \
    --baseline skills/deslopping-text/scripts/baselines/docs.json
```

`docs_corpus.py` fetches the docs folders of 17 projects, each at its last commit before 30
November 2022, when ChatGPT was released, and drops their site generators' syntax. Then
`measure.py` prepares each page as it prepares any document. Eight projects make the n-gram
reference (`docs-ngrams.npz`, 2,342 pages and 2.66M words, built locally and git-ignored) and
the other nine the baseline, so the reference has never seen the baseline's projects, just as
it has never seen the page you score. The baseline is parsed with `en_core_web_sm`, the CLI
default, and has no decider features. Rebuild both:

```bash
python examples/complexity_measures/docs_corpus.py
python examples/complexity_measures/baseline.py --build-ngrams \
    --ngrams skills/deslopping-text/scripts/baselines/docs-ngrams.npz \
    --name "8 software-docs projects before 2022-11-30 (docs_corpus.py reference split)" \
    ~/.cache/strands-decider/docs/corpus/reference
python examples/complexity_measures/baseline.py ~/.cache/strands-decider/docs/corpus/baseline \
    --spacy-model en_core_web_sm \
    --ngrams skills/deslopping-text/scripts/baselines/docs-ngrams.npz \
    --name "Software docs: 9 projects before 2022-11-30 (docs_corpus.py baseline split)" \
    --out skills/deslopping-text/scripts/baselines/docs.json
```

| Project | Repository | License | Used for | Pages | Words |
| --- | --- | --- | --- | --- | --- |
| Rust RFCs | rust-lang/rfcs | MIT or Apache-2.0 | reference | 529 | 784,631 |
| Swift Evolution | apple/swift-evolution | Apache-2.0 | reference | 378 | 568,158 |
| Kubernetes docs | kubernetes/website | CC BY 4.0 | reference | 413 | 362,886 |
| Docker docs | docker/docs | Apache-2.0 | reference | 527 | 388,878 |
| The Rust Book | rust-lang/book | MIT or Apache-2.0 | reference | 105 | 148,501 |
| The Cargo Book | rust-lang/cargo | MIT or Apache-2.0 | reference | 42 | 51,437 |
| rustc dev guide | rust-lang/rustc-dev-guide | MIT or Apache-2.0 | reference | 151 | 136,549 |
| Angular guides | angular/angular | CC BY 4.0 | reference | 197 | 222,604 |
| FastAPI | tiangolo/fastapi | MIT | baseline | 100 | 82,944 |
| Hugging Face Transformers | huggingface/transformers | Apache-2.0 | baseline | 60 | 73,770 |
| Vue guide | vuejs/docs | MIT | baseline | 52 | 50,726 |
| React docs | reactjs/reactjs.org | CC BY 4.0 | baseline | 87 | 80,709 |
| Electron tutorials | electron/electron | MIT | baseline | 63 | 39,121 |
| spaCy usage guides | explosion/spaCy | MIT | baseline | 23 | 62,408 |
| Pydantic | pydantic/pydantic | MIT | baseline | 23 | 22,205 |
| Go design proposals | golang/proposal | BSD-3-Clause | baseline | 99 | 258,444 |
| Deno manual | denoland/manual | MIT | baseline | 132 | 52,063 |

The commits are in `docs_corpus.py`. The baseline keeps the 524 pages with at least 200
words. Its medians, with the middle 80% of pages, against Wikipedia's:

| Feature | Wikipedia | Software docs |
| --- | --- | --- |
| Object relatives with a relativizer, per 1k words | 0.11 (0 to 1.27) | 0 (0 to 1.83) |
| Object relatives without a relativizer, per 1k words | 0.45 (0 to 1.81) | 1.00 (0 to 3.77) |
| Dependency length | 2.25 (2.16 to 2.36) | 2.19 (2.07 to 2.31) |
| Stacked noun compounds, per 1k words | 1.68 (0 to 3.93) | 3.67 (0 to 9.12) |
| Unattested pairs, per 1k pairs | 150 (101 to 212) | 202 (145 to 297) |
| Trigram perplexity | 213 (118 to 337) | 189 (126 to 376) |

The two are not fully comparable: Wikipedia was parsed with `en_core_web_trf` and scored
against a 20M-word reference, the docs with `en_core_web_sm` against a 2.66M-word one. The
smaller reference also misses some ordinary pairs, such as "handler can" and "for agents" in
the Interventions page of the Strands docs.

## What you get

Output for `sample.txt` with `--no-decider`, trimmed:

```json
{
  "size": { "tokens": 138, "sentences": 10, "words": 115 },
  "rates": {
    "object_relatives_with_relativizer_per_1k_words": 8.696,
    "object_relatives_without_relativizer_per_1k_words": 17.391,
    "denominal_verbs_per_1k_sentences": null,
    "inanimate_animate_pairs_per_1k_sentences": null,
    "dependency_length": 1.952,
    "stacked_noun_compounds_per_1k_words": 34.783,
    "mean_word_surprisal": 3.92,
    "unattested_pairs_per_1k_pairs": 519.6,
    "trigram_perplexity": 1942.1
  },
  "human_comparison": {
    "stacked_noun_compounds_per_1k_words": {
      "value": 34.783, "human_mean": 1.839, "human_sd": 1.588, "z": 20.74, "percentile": 100.0,
      "rank_z": 2.64
    },
    "unattested_pairs_per_1k_pairs": {
      "value": 519.6, "human_mean": 156.209, "human_sd": 51.71, "z": 7.03, "percentile": 100.0,
      "rank_z": 2.64
    }
  },
  "relative_difficulty": 1.76,
  "short_document": true,
  "flesch_reading_ease": 7.57,
  "reading_load": 26.6,
  "reading_load_per_100_words": 23.13,
  "overall_difficulty": 8.48
}
```

- **Totals** (not shown) count absolute hits — shorter docs with the same density finish lower.
- **Rates** are the paper's densities, comparable across documents of any length.
- **`human_comparison`** places each rate in the human corpus: `z` is standard deviations from
  the human mean, `percentile` the share of human documents below it (ties count half), and
  `rank_z` that percentile in standard-normal units, which stays within about ±2.65 for 121
  documents. Where most human documents score 0, as for denominal verbs, `z` can run past 10
  while `rank_z` cannot.
- **`relative_difficulty`** averages the `rank_z` values. 0 is a typical human document, and
  higher is harder to read.
- **`short_document`** is true under 200 words, where a few hits swing every rate.
- **Flesch Reading Ease**, **reading load** and **`overall_difficulty`** are this example's own
  additions, not the paper's. Reading load sums hits with the hand-picked weights in
  `LOAD_WEIGHTS`.

With `--show-hits` the script also prints each flagged sentence with its reasons, and the
rare words, so you can judge the rules, the prompts and the thresholds yourself.

## Review a pull request

`review_pr.py` scores the docs and comments a GitHub PR adds or changes:

```bash
python skills/deslopping-text/scripts/review_pr.py https://github.com/OWNER/REPO/pull/123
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

- **Not a replication.** The n-gram measures follow the paper's method with a 20M-word Wikipedia
  reference, which is probably much smaller than the paper's, so their absolute values are not
  comparable with its Figure 5. The software-docs reference has 2.66M words.
- **The difficulty is inferred, not measured.** The paper ties each feature to harder reading
  through the earlier studies in the table, and did not test readers on the texts it scored.
  Neither does this example.
- **Short documents swing.** Under 200 words (`short_document`), one hit moves a rate by
  several standard deviations: one noun stack in the 49-word plain policy paragraph puts it
  12 standard deviations above Wikipedia.
- **Match the genre.** Wikipedia is the paper's reference for dependency length, but other
  genres differ: in the paper, chat has a fifth of Wikipedia's stacked nouns, and software
  docs here have twice its stacked nouns. Score docs against `docs.json`, and build a baseline
  from human writing of any other genre you score, from before 2023 where you can.
- **Prompts and thresholds are illustrative.** The paper's classifier (Jev, a hosted API)
  is not this decider. The cutoffs in `CUTOFFS` were chosen for E2B and E4B on small labelled
  samples; tune the `noul` instructions and the cutoffs on your own labelled sample, and add
  an entry for any other decider model, before trusting counts at scale. Adding one
  worked yes and one worked no to each question's instructions (one-shot) did not clearly
  help, so the prompts stay without them. For inanimate subjects, ROC AUC was 0.94 against 0.95,
  with the same hits at 0.5. For denominal verbs it was 0.60 against 0.56, and at 0.5 it traded
  recall for precision (77% precision and 40% recall, against 72% and 53%).
- **How far the inanimate-subject prompt was checked.** An earlier prompt asked whether the
  subject was inanimate, and the decider said yes to 96 of 98 candidates in the vLLM doc
  ("a request arrives", "batching happens"). The current prompt asks about the verb; it says
  yes to 10 of the 98. On the 330 [MOH-X](https://github.com/RuiMao1988/Sequential-Metaphor-Identification/tree/master/data/MOH-X)
  verb-metaphor sentences whose target verb has
  an active non-person subject, with metaphorical use as the label, it scores precision 0.86
  and recall 0.50, against 0.59 and 0.78 for the earlier prompt (both with `E2B-gemma4-v2-2611`,
  the decider before E4B). MOH-X labels metaphor in general, not this feature exactly, so read
  these as a rough check.
- **The prefilter depends on the corpus.** A verb whose lemma the baseline corpus never uses
  as a noun ("footnote" in WikiText) is not asked about, so build the baseline from the genre
  you score.
