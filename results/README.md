# Model × Instance Performance Evaluation

This branch records performance measurements for strands-decider models across
different compute instance types over time. It is an experiment log, not a
product deliverable — treat each entry as append-only.

## Layout

```
results/
  README.md          ← this file
  summary.csv        ← one row per run, flat columns for quick analysis
  runs/
    YYYY-MM-DD/
      <run-id>.json  ← full per-run record (metadata + metrics)
      <run-id>.log   ← optional raw log/output from the benchmark tool
```

- `runs/<date>/<run-id>.json` is the source of truth for a single measurement.
- `summary.csv` is a derived rollup — regenerate it from the JSON files, don't
  hand-edit.
- `<run-id>` convention: `<model>_<instance>_<YYYYMMDD-HHMMSS>` with slashes
  replaced by `-` (e.g. `decider-0.5b_g5.xlarge_20261209-143022`).

## Per-run JSON schema

See `runs/_schema.json` for the canonical schema. Required fields:

| field              | type   | notes                                                  |
|--------------------|--------|--------------------------------------------------------|
| `run_id`           | string | unique, matches filename                               |
| `timestamp_utc`    | string | ISO-8601, e.g. `2026-12-09T14:30:22Z`                  |
| `model`            | string | model name / HF id / checkpoint                        |
| `model_revision`   | string | git sha, HF revision, or checkpoint path               |
| `instance_type`    | string | e.g. `g5.xlarge`, `p5.48xlarge`, `inf2.24xlarge`       |
| `accelerator`      | string | e.g. `A10G`, `H100`, `Trainium2`, `cpu`                |
| `backend`          | string | `vllm`, `transformers`, `neuron`, …                    |
| `backend_version`  | string | package version of the backend                         |
| `workload`         | object | `{name, batch_size, prompt_tokens, output_tokens, …}`  |
| `metrics`          | object | see below                                              |
| `notes`            | string | free-form                                              |

### Minimum metrics

- `latency_ms_p50`, `latency_ms_p95`, `latency_ms_p99`
- `throughput_rps` (requests / sec) **or** `throughput_tok_s` (tokens / sec)
- `ttft_ms_p50` for streaming/generation workloads
- `cost_usd_per_1k_requests` (optional, derived)

## Workflow

1. Pick a `(model, instance_type, workload)` cell.
2. Run the benchmark (`benchmark/` or `evaluation/bench_local.py`).
3. Save the raw output to `runs/<date>/<run-id>.log`.
4. Write the structured `runs/<date>/<run-id>.json`.
5. Regenerate `summary.csv` (append the new row).
6. Commit with message `perf(<model>/<instance>): <summary>`.

## Status

See `summary.csv` for coverage. Cells with no row yet are untested.
