# c6g.2xlarge × E2B-gemma4-v2-2611 — FAIL (infeasible-under-budget)

No `summary.json`, `manifest.json`, or plots — the benchmark runner
exited before producing any artifacts. Root cause is architectural
(Graviton2 lacks native bf16 ISA; the gemma4-v2 weights are stored in
bf16; both load-time cast and inference-time BLAS fallback are
pathological on this CPU). Details are in the sibling `.json` record.

Measured steady-state `c=1` latencies on this host under `--dtype bfloat16`:

| Input tokens | Latency |
|--------------|---------|
| ~101         | 13 s    |
| ~250         | 27 s    |
| ~700         | 73 s    |
| ~2700        | 314 s   |

Lambda arm64 steady-state parity for `gemma4` cannot be measured on
Graviton2. Re-run on Graviton3 (`c7g.*`) or Graviton4 (`c8g.*`), which
have the SVE/SVE2 bf16 intrinsics oneDNN requires.
