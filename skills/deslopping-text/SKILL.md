---
name: deslopping-text
description: >
  Reviews the docstrings, code comments, doc sections and PR description a change adds, before
  a pull request is created or updated. Finds the blocks over a word limit with a bundled
  script, has one subagent write a shorter, plainer version of each and another pick the
  better of the two, and applies the winners. Use before opening or pushing to a PR, or when
  asked to deslop, shorten or simplify docs, docstrings or comments.
---

# Deslopping text

Long docs are hard to read. Run this review before you create or update a pull request: it
finds the docs the change adds that are over a word limit, writes a shorter version of each,
and keeps whichever version is better.

It bundles one CLI script, `scripts/find_long.py`. Run it; you do not need to read it. It
lists the blocks over `--max-words` words (default 100), longest first, and with `--out DIR`
writes each one to a folder of its own. It needs only Python 3.10 or later; `--pr` also needs
the `gh` CLI, logged in.

## Review checklist

Copy this checklist and track progress:

```
Deslop review:
- [ ] 1. Find the long blocks in the change
- [ ] 2. Start one rewriter subagent per block
- [ ] 3. Start one judge subagent per block
- [ ] 4. Apply the winners
- [ ] 5. Report back
```

**Step 1. Find.** From the repository root, before the PR exists:

```bash
python skills/deslopping-text/scripts/find_long.py --diff origin/main \
  --exclude 'tests/*' --limit 10 --out .context/deslop
```

This reads the blocks the branch adds or changes, uncommitted and untracked files included.
If you have drafted the PR description, save it to a file and add the file's path to the
command. To update an open PR instead, use `--pr URL` in place of `--diff`: it also reads the
PR description. Exclude test data and fixtures with `--exclude`. `--limit` caps the review at
the longest blocks; raise it if the change is large. For the file types read, see
[references/file-types.md](references/file-types.md).

If nothing is flagged, stop: report that no block is over the limit.

**Step 2. Rewrite.** For each folder in `.context/deslop/` (listed in `blocks.json`), start a
subagent with the rewriter prompt in [references/prompts.md](references/prompts.md). Start
them all at once; each one writes `rewrite.txt` next to `original.txt`.

**Step 3. Judge.** When the rewriters are done, start a new subagent per folder with the judge
prompt in [references/prompts.md](references/prompts.md). Do not reuse a rewriter as the
judge. Each one writes `verdict.json`, with `choice` set to `rewrite` or `original`.

**Step 4. Apply.** For each `verdict.json` with `"choice": "rewrite"`:

1. Open the source file at the `path` and `line` in `blocks.json`.
2. Replace the block's text with `rewrite.txt`. Keep the file's comment markers, indentation,
   docstring section headings (`Args:`, `Returns:`, `@param`) and line length.
3. For the PR description, use the new text when you create or update the PR.

Leave the blocks whose verdict is `original` as they are. Then run the repository's lint and
tests: a docstring edit can break a doctest or a line-length check.

## Report back

Give a table with one row per block: `PATH:LINE`, words before and after, the verdict and the
judge's reason. Below it, list each name, number or caveat a kept rewrite dropped, from
`verdict.json`. Quote source text verbatim; do not paraphrase it.
