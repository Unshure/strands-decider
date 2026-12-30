# Report fields

## measure.py

`measure.py FILE` prints one JSON object. Then, with `--show-hits`, it prints each flagged
sentence followed by `=> kind: detail` for each reason. With `--by-paragraph`, it prints each
paragraph that has a flag: its word count, its reading load and that load's share of the whole
text's, then a line per flagged sentence with the sentence's first words and its reasons, then
the paragraph's rare words. The paragraphs come in order of reading load, highest first, and
are scored without the decider. A heading, a list item and a quote line each count as a
paragraph. Either option ends with the rare words of the whole text.

| Field | Meaning |
| --- | --- |
| `overall_difficulty` | 0 to 10, lower is easier: the mean of a Flesch part and a load part |
| `flesch_reading_ease` | higher is easier; under 30 is hard |
| `reading_load_per_100_words` | the weighted flag counts per 100 words |
| `reading_load` | the weighted flag counts for the whole text, so longer texts score higher |
| `totals` | the count of each feature |
| `rates` | the paper's rates per 1,000 words or per 1,000 sentences |
| `human_comparison` | each rate placed among the human documents in the baseline: `scripts/baselines/wikitext103.json`, or another named with `--baseline`, such as `docs.json` for software docs |
| `relative_difficulty` | the mean of those placements, in standard-normal units: 0 is a typical human document, and higher is harder to read |
| `short_document` | true under 200 words, where a few hits swing every rate |
| `size` | the tokens, sentences and words scored |

Before scoring, `measure.py` removes fenced code, front matter, tables, images, link targets,
markdown markers and HTML, and replaces each inline code span with the word `code`.

## review_pr.py

`report.md` is for people to read. `report.json` has the same data:

| Field | Meaning |
| --- | --- |
| `overall.before`, `overall.after` | all changed blocks in files, scored as one text |
| `overall.description` | the PR description, scored as one text |
| `items[]` | one entry per scored block |
| `items[].path`, `.line`, `.url` | where the block is; `path` is `PR description` for the description |
| `items[].kind` | `docstring`, `comment`, `section` or `message` (a patch message) |
| `items[].name` | a qualified name, ``above `code line` ``, or a heading path |
| `items[].status` | `added` or `changed` |
| `items[].before`, `.after`, `.change` | the scores; `before` is null when the block is new or the old one was too short |
| `items[].new_flags[]` | `kind`, `sentence`, `detail` for each flag that the old version did not have |
| `short` | the number of changed blocks under `--min-words` (default 25), which are not scored |
| `skipped` | files that could not be read, with the reason |

To fix a PR's text, work through `items` in order of `change`, largest first, then `after`,
highest first.

## File types review_pr.py reads

- Python: docstrings and `#` comment blocks.
- C-family languages, Rust, Go, Java, Kotlin, Swift, JS, TS, CSS and proto: `//` and `/* */`
  blocks, JSDoc tags, Rust doc comments.
- Shell, YAML, Dockerfiles, TOML, Terraform, Ruby, Makefiles and similar: `#` comment blocks.
  SQL and Lua: `--` comment blocks. HTML and XML: `<!-- -->` comments.
- Markdown, MDX, reStructuredText and plain text: one block per heading. MDX imports,
  exports and `{/* comments */}` are dropped, and JSX tags are removed but their text kept.
- Notebooks: markdown cells and code-cell comments.
- Patches: the patch message, and the prose in the added lines.
- Any other text file: the whole file if it reads as prose, else its prose-like comment
  blocks. Binaries, lockfiles, data files and `LICENSE` files are skipped.

Not read: markdown tables, commit messages, string literals (error messages, help text), Lua
and Haskell block comments, and `<script>` comments in Vue and Svelte files.
