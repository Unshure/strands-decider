---
name: deslopping-text
description: >
  Scores docs, comments, docstrings and PR descriptions for hard-to-read "AI slop" (long-range
  dependencies, stacked nouns, object relative clauses, rare words, low Flesch) with bundled
  CLI scripts, and guides a score, fix and rescore rewrite loop. Use when asked to deslop,
  simplify, or check the readability of a draft, a markdown file, the docs and comments in a
  GitHub pull request, or text an agent wrote.
---

# Deslopping text

This skill bundles two CLI scripts in `scripts/`. Run them; you do not need to read them.

- `scripts/measure.py FILE` scores one file: a draft, a markdown doc, or a PR description
  saved to a file.
- `scripts/review_pr.py PR_URL` scores the docs and comments a GitHub PR adds or changes, and
  the PR description. It writes `report.md` and `report.json`, and never writes to the PR.

## Setup

Use the project's Python environment:

```bash
pip install strands-decider spacy wordfreq
python -m spacy download en_core_web_sm
```

`review_pr.py` also needs the `gh` CLI, logged in (`gh auth status`).

## Commands

The paths are from the repository root. Use `--no-decider` in the rewrite loop: it finishes in
seconds. The decider adds the noun-used-as-a-verb check, whose flags have mostly been wrong
([references/flags.md](references/flags.md#denominal)). Without a Lambda stack it takes
minutes. The decider is E2B, the model the Lambda stack serves; only if the user asks for
E4B, pass `--model StrandsAgents/strands-decider-E4B-gemma4-v2-2611`, with which `measure.py`
also checks for things given a mind or a will ("the function swallows the error").

```bash
python skills/deslopping-text/scripts/measure.py draft.md --no-decider --show-hits
python skills/deslopping-text/scripts/review_pr.py https://github.com/OWNER/REPO/pull/N \
  --no-decider --out .context/readability
```

### Decider on a Lambda stack

If a [`deploy/lambda`](../../deploy/lambda/README.md) stack is deployed, send the decider
questions to its Function URL. This is much faster than the local default, which loads the
model on every call.

1. Get AWS credentials for the account that holds the stack, with `lambda:InvokeFunctionUrl`
   and `lambda:InvokeFunction` on the function. Check with `aws sts get-caller-identity`.
2. Find the Function URL in the stack outputs, if you do not have it:

   ```bash
   aws cloudformation describe-stacks --region REGION --stack-name STACK \
     --query "Stacks[0].Outputs[?OutputKey=='FunctionUrl'].OutputValue" --output text
   ```

3. Pass it with `--lambda-url URL`, or set `STRANDS_DECIDER_LAMBDA_URL`. Both scripts need
   `pip install botocore` to sign the requests.

The maintainers' stack is `strands-decider-e2b-gemma4-v2-2611-lambda` in us-west-2, account
697547269842, at
`https://k3ebmdxso7nx3ua66fsbv2sq5a0vfegr.lambda-url.us-west-2.on.aws/`. Only credentials for
that account can call it.

The scripts call `GET /health` first. After a deploy, the first answer can take several
minutes. `--concurrency` (default 8) sets how many requests run at once. A 403 means the
credentials are missing, expired or for another account.

`measure.py` prints a JSON report, then each flagged sentence with its reasons, then the rare
words. It writes inline code as the word `code`. `review_pr.py` puts the original text back in
its report. For the fields of both reports and the file types `review_pr.py` reads, see
[references/reports.md](references/reports.md).

## Reading the score

- `overall_difficulty` is 0 to 10. **Lower is easier.** Plain prose scores about 2 to 4, and
  dense technical docs about 4 to 6. Above 6 is hard.
- Compare a text only with its own earlier version. Use the same options for both runs: a run
  with the decider and a run without it give different scores for the same text.
- Text under about 25 words gives noisy scores. Judge it by its flags.
- The flags and the rare words show what to fix. The score shows only which text to fix
  first, and whether a rewrite helped.

## Rewrite loop

Copy this checklist and track progress:

```
Deslop progress:
- [ ] 1. Score the text and note the baseline score in your reply (no file needed)
- [ ] 2. Sort the flags into real problems and false positives
- [ ] 3. Rewrite the sentences with real problems, and replace filler rare words
- [ ] 4. Score again with the same options, and check the new flags too
- [ ] 5. Read the new text in full and check that no fact was lost
- [ ] 6. Stop, or go back to step 2
```

**Step 2.** For each flag kind, [references/flags.md](references/flags.md) says what it means,
how to fix it, and which flags are usually false positives. Product names ("AWS Lambda
function") and parser mistakes are false positives. Do not rewrite them. A long-dependency
flag is real at 5 or more words; at 3 or 4, fix it only if the sentence is hard to read.

**Step 3.** Fix the reason in the flag. Do not rewrite the whole text.

- Long-range dependencies: the flag lists each far word and the word it attaches to, as
  `word -> head`. Bring each pair closer: split the sentence where a new action starts, or
  move the asides to the end.
- Object relative clause: put the clause's subject first, often in a new sentence.
- Stacked nouns: change one noun to a verb, or add "of" or "for".
- Rare words: replace formal filler with the plain word that means the same thing
  ("subsequent to" with "after", "effectuate" with "make"). Keep the terms a reader needs:
  names, technical terms and defined words.

Keep every fact, number, name and caveat. Do not add a doer that the source does not name.

**Step 4.** The score should go down. A fix can move a long dependency to a new place instead
of removing it, so check the flags on the sentences you wrote, too. If the score goes up, read
the change again: plain words with many syllables can lower Flesch even when the text is
easier to read.

**Step 6.** Stop when no real flags are left and the rare words are terms the reader needs,
when the score drops by less than 0.2 in a round, or after three rounds.

## Do not game the score

A lower score must mean easier text. Splitting sentences raises Flesch quickly, so check each
split: every new sentence must make one complete statement, and the links between ideas
("so", "because", "then") must stay. Do not:

- cut the text into short, choppy sentences that lose those links;
- delete content, caveats or numbers to remove flags;
- replace a precise term with a vague one to lower the rare-word count.

If the only way to remove a flag is one of these, leave the flag and say why.

## Report back

Give the score before and after, the number of flags fixed and the number left as false
positives, and the rewritten text or diff. Show source sentences verbatim. Do not paraphrase
them.
