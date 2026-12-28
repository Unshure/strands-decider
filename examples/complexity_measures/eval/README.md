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

`--score distance_from_human` ranks the pair by distance from the human baseline instead of
`overall_difficulty`. `--no-decider` runs parse-only, without a server.

Exits `0` if every pair's prediction matches the label, non-zero otherwise. The JSON
output names which pair disagreed and what the two scores were, so you can see whether
a tweak to weights, prompts, or thresholds helped or hurt.

## Adding a pair

1. Drop the two documents into `data/` under names that describe them.
2. Append a line to `dataset.jsonl` with the two paths and the ground-truth direction.
3. If the truth is "same," set `harder: "same"` and lean on `SAME_TOLERANCE`.
4. Re-run. A regression in accuracy means the last change to `measure.py` lost signal
   on real text, not just synthetic cases.
