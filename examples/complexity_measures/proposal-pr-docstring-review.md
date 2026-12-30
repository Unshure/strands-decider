# Proposal: score the docstrings a pull request changes

**Status:** proposal. Nothing here is built yet except `measure.py` and its eval set.

## Summary

A GitHub workflow runs on every pull request that touches Python files. It finds each
docstring the PR adds or changes, scores the old and new versions with `measure.py`, and posts
one report. The report shows the score change and, more usefully, the sentences that the PR
made harder to read, with the reason for each. It does not block the merge.

The aim is to catch hard-to-read docstrings while the author still has the context to fix
them, and to give the author, or the agent that wrote the change, feedback it can act on.

## What the report shows

One comment per PR, updated on each push. For each changed docstring:

| file | object | before | after | change |
| --- | --- | --- | --- | --- |
| `backends/llama_cpp.py` | `LlamaCppBackend.load` | new | 4.8 | |
| `core/render.py` | `render` | 3.1 | 5.6 | +2.5 |
| `core/read.py` | `read` | 4.0 | 3.2 | −0.8 |

Under the table, for each docstring that got harder, the sentences flagged in the new version
and not in the old one:

> **`core/render.py` · `render`** (3.1 → 5.6)
>
> - *Stacked nouns:* "the state token id prefix length check"
> - *Long-range dependency, 9 words:* "The ids, which the tokenizer returns with the question
>   appended after the state and the image placeholders, are …"

The flagged sentences are the main signal. The numbers only rank which docstrings to read
first. A reviewer reads the flags and decides, and so can an agent: it gets the same list as
structured JSON.

## How it works

### 1. Find the changed docstrings

For each `.py` file in `git diff --name-only base...head`, parse the base and head versions
with `ast`. Collect the docstring of the module, and of every class, function and method, keyed
by its qualified name (`LlamaCppBackend.load`). Compare the two sets:

- **Added:** in head only. Score it alone.
- **Changed:** in both, with different text. Score both and report the change.
- **Removed or unchanged:** skipped.

A renamed function shows up as one removed and one added docstring. That is acceptable for a
first version.

### 2. Prepare the text

Docstrings are not plain prose, so prepare them before scoring:

- Drop doctest blocks (`>>>` lines and their output) and indented code examples, as
  `measure.py` already drops fenced code.
- Replace inline code (backticks) with the word "code", as `measure.py` already does.
- Treat each entry of an `Args:` / `Returns:` / `Raises:` section, or each `:param:` line, as
  its own sentence, so a parameter list is not read as one long sentence.

No docstring under `src/` uses these sections today; they are plain prose. So the last step
matters less here than in other projects.

### 3. Score

Run the parse-based checks on every docstring: long-range dependencies, stacked nouns, object
relative clauses, rare words and Flesch. They need only spaCy and take milliseconds. Run the
two decider checks (denominal verbs, and inanimate subjects with agent verbs) only when a
decider server is available, as described below.

### 4. Report

Render the table and the flags as markdown. Write the same data as JSON. Post the markdown as
the PR comment and as the job summary, and upload both files as a workflow artifact.

## The workflow

Two workflows, so that code from a fork never runs with write access:

1. **`docstring-score.yml`**, on `pull_request`, with `permissions: contents: read`. It checks
   out the PR, scores it, and uploads the report as an artifact. It has no secrets and cannot
   write to the PR, so it is safe on fork PRs.
2. **`docstring-report.yml`**, on `workflow_run` after the first one completes, with
   `pull-requests: write`. It downloads the artifact and posts or updates the comment. It never
   checks out or runs PR code.

This is the standard split for commenting on fork PRs. It avoids `pull_request_target` with a
checkout of the PR head, which would run untrusted code with write access.

A sketch of the first workflow:

```yaml
name: docstring-score
on:
  pull_request:
    paths: ["**/*.py"]
permissions:
  contents: read
jobs:
  score:
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          fetch-depth: 0
          persist-credentials: false
      - run: pip install strands-decider spacy wordfreq && python -m spacy download en_core_web_sm
      - run: >
          python examples/complexity_measures/review_docstrings.py
          --base "origin/${{ github.base_ref }}" --head HEAD
          --out report.md --json report.json
      - uses: actions/upload-artifact@<pinned sha>
        with:
          name: docstring-report
          path: report.*
```

The report step never fails the job. A scoring error is written into the report instead.

## Running the decider in CI

The two decider checks need a model server in the job. Options, cheapest first:

1. **Parse-only.** Skip the decider checks in CI. This gives four of the six checks plus Flesch,
   with no model download and no server. Start here.
2. **A server inside the job.** Run `strands-decider serve
   StrandsAgents/strands-decider-E2B-gemma4-v2-2611 --device cpu` on its default address,
   127.0.0.1, so nothing outside the runner can reach it, and cache the model weights with
   `actions/cache` keyed on the model revision. This has not been measured on a GitHub CPU
   runner yet. The weights are several GB, and one question took about 0.5 s on an Apple MPS
   laptop, so a CPU runner is likely slower. The script also has to send its requests
   concurrently, not one sentence at a time as it does now.
3. **A shared deployed server.** Faster, but the workflow would need credentials, and fork PRs
   could not use it. Leave this out of the first version.

## Short text

Docstrings are short, and the scores are noisy on short text. While building the eval set,
Flesch went to −66 on a one-paragraph answer of about 120 words. So:

- Show a number only for docstrings of at least about 40 words. Shorter ones get flags only.
- Add one line for the whole PR: the changed docstrings joined together, before and after.
  That has enough text for a stable score.
- Compare each docstring with its own previous version, not with a fixed cutoff. Scores
  depend on the subject: in the eval set, PubMed abstracts and casual dialogue are about five
  points apart.

## Known limits

These come from building `measure.py` and its eval set:

- **The inanimate-subject check is wrong for docstrings.** "Returns the ids" and "This class
  loads…" are normal docstring style, and the check flags them. Give it zero weight in
  docstring mode, or drop it.
- **Flesch punishes plain words with many syllables.** A rewrite in plain English can score
  harder than dense jargon. It is one input, not the verdict.
- **Padding is not detected.** A long, smooth docstring that repeats itself scores well. A
  per-sentence decider question such as "Does this sentence add anything the docstring has not
  said?", with the whole docstring as the state, would cover it. That is not built yet.
- **Undefined names are not detected.** Replacing inline code with "code" hides whether the
  reader knows the name. The decider question "Does this use a name the docstring does not
  explain?" would cover it.
- **Any number can be gamed.** An agent that is told to lower the score will write short,
  choppy sentences. Keep the report advisory, and keep a set of before/after docstring pairs
  judged by people, like `eval/`, to check that lower scores still mean easier text.

## Rollout

1. **Local command.** `review_docstrings.py --base origin/main` prints the report. Authors and
   agents can run it before they push.
2. **Workflow, parse-only, report-only.** Turn it on for this repository and read the reports
   for a few weeks.
3. **Add the decider checks**, if the CPU runtime is acceptable.
4. **Build a docstring eval set** from PRs where reviewers agreed that a docstring got better
   or worse. Tune the weights on it.
5. **Decide on gating.** Only if the eval set supports it, and only for large score increases
   on long docstrings.

## Work needed

- `review_docstrings.py`: docstring extraction with `ast`, before/after matching, text
  preparation, and the markdown and JSON report.
- In `measure.py`: a parse-only mode, per-mode weights (no inanimate-subject weight for
  docstrings), concurrent decider requests, and a list of flags that appear in the new version
  but not in the old one.
- The two workflow files.
- Docstring pairs for `eval/dataset.jsonl`.

## Open questions

- Should this cover markdown docs too? `measure.py` already handles them, and the PR #138
  overview test showed the same loop working on a PR description.
- Comment on every PR, or only when a docstring got harder?
- Which decider size is worth the CI time: E2B, or E4B for better accuracy?
