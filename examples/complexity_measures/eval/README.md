# measure.py evaluation set

A labelled set of before/after document pairs for sanity-checking changes to
`measure.py`. Each pair names which side is harder to read; the runner scores both
with `measure` and checks whether `overall_difficulty` agrees.

## Format

`dataset.jsonl`, one JSON object per line:

```json
{"id": "...", "a": "data/...", "b": "data/...", "harder": "a" | "b" | "same", "notes": "..."}
```

Paths resolve relative to this folder. `harder` is the ground truth. `same` pairs
require the two composite scores to differ by less than `SAME_TOLERANCE`
(`run_eval.py`).

## Current pairs

| id | a | b | harder | source of truth |
| --- | --- | --- | --- | --- |
| `vllm-inference-flow.full-rewrite` | `ed3e89a` | `208b7a1` | `a` | Author rewrite of a design doc; agentic reviewers scored 6.8 - 6.0 |
| `policy-formal-vs-plain` | formal | plain | `a` | A short membership-policy paragraph and its plain-English rewrite. The reading-load features barely separate the two; Flesch carries the signal. |

## Run

```bash
strands-decider serve StrandsAgents/strands-decider-E4B-gemma4-v2-2611 --port 8099
python examples/complexity_measures/eval/run_eval.py
```

`--score relative_difficulty` ranks the pair by `relative_difficulty`, the paper's features
placed against the human baseline, instead of `overall_difficulty`. `--baseline` names another
baseline, such as `skills/deslopping-text/scripts/baselines/docs.json`. `--no-decider` runs
parse-only, without a server.

Exits `0` if every pair's prediction matches the label, non-zero otherwise. The JSON
output names which pair disagreed and what the two scores were, so you can see whether
a tweak to weights, prompts, or thresholds helped or hurt.

## Human against AI text

`human_vs_ai.py` asks whether the scorer finds AI-written text harder to read than human text
on the same topic, as the paper does. It reads a local `human_vs_ai/` folder, which git
ignores because scoring a document never needs it: `topics.jsonl`, the lead section of each
topic's Wikipedia article as of its last revision before 2020 (`human/<slug>.txt`), and a
lead of the same length per topic from each model (`ai/<model>/<slug>.txt`). The set used so
far has 20 topics and leads from Claude Opus 5.5, Claude Sonnet 5.5 and GPT 5.6 Terra. For
`relative_difficulty` and every feature, the script reports how often the AI text scores
harder than the human text on the same topic (with a sign test), and how often a random AI
text outscores a random human one (ROC AUC, the single-document question):

```bash
python examples/complexity_measures/eval/human_vs_ai.py --out /tmp/human_vs_ai.json
```

## Rechecking the hand labels

`check_labels.py` reruns the current decider questions, cutoffs and object-relative rule on
the hand-labelled candidates in [`labels/`](labels/README.md) and prints how they agree:
recall, precision (unclear labels counted as wrong, then as right) and ROC AUC for denominal
verbs and inanimate subjects, and how many labelled object-relative hits the rule still
counts. Run it after changing a question, a cutoff, the decider model or the rule; the
README's precision figures come from these labels.

```bash
python examples/complexity_measures/eval/check_labels.py                 # needs a decider server
python examples/complexity_measures/eval/check_labels.py --no-decider    # the rule only
```

## Adding a pair

1. Drop the two documents into `data/` under names that describe them.
2. Append a line to `dataset.jsonl` with the two paths and the ground-truth direction.
3. If the truth is "same," set `harder: "same"` and lean on `SAME_TOLERANCE`.
4. Re-run. A regression in accuracy means the last change to `measure.py` lost signal
   on real text, not just synthetic cases.
