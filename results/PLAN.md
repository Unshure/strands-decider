# Model × Instance Performance Evaluation — Plan

Status: **draft, awaiting approval before any EC2 launches.**
Account: `905418241359` (Admin). Region (proposed): `us-west-2`.

## Goal

Measure, for each `(model, instance_type)` cell we care about:

1. **Peak successful requests per second** (throughput sweep, 1,024-tok requests).
2. **p50 request latency at concurrency 1** (serial latency sweep, mixed input lengths).
3. **Failure rate**, OOM / crash occurrence.
4. **$ per 1 M decisions** (hourly instance cost ÷ measured RPS).

Scope boundary from the `benchmark-decider` skill: the suite is designed to compare a
*candidate against a baseline within one environment*, not to rank environments against
one another. We respect that — each instance type is its own environment with its own
baseline — and compute the cross-environment ranking ourselves by aggregating each
env's `summary.json` into `results/summary.csv`.

The evaluation runs in two parts:

- **Part 1 — small-model sweep across a wide instance variety.** Only models that fit
  on the small / cheap instances we actually care about deploying on.
- **Part 2 — full-size (incl. 31B) sweep on larger same-family instances + a P-series
  ceiling run.**

---

## Part 1 — small-model sweep

### Instance matrix

| Family                | Instance        | Accelerator        | VRAM / RAM       | ~$/hr | Rationale                                                                                                            |
|-----------------------|-----------------|--------------------|------------------|-------|----------------------------------------------------------------------------------------------------------------------|
| Nvidia L4             | `g6.xlarge`     | 1× L4              | 24 GB VRAM       | $0.80 | Single-GPU Nvidia baseline — newer/cheaper than g5, most likely perf/$ winner for GPU deployments.                   |
| Nvidia L40S           | `g6e.xlarge`    | 1× L40S            | 48 GB VRAM       | $1.86 | "Big single GPU" row — L40S stands in for H100 at a fraction of the cost. Tests whether a bigger GPU helps at all.   |
| AWS Trainium          | `trn1.2xlarge`  | 1× Trainium        | 32 GB HBM        | $1.34 | Current-gen Neuron (replaces Inf2, which is being deprecated).                                                       |
| Intel CPU (AMX)       | `c7i.2xlarge`   | none               | 16 GB RAM        | $0.36 | Modern x86 inference floor. AMX matrix extensions make this the honest "no-GPU" baseline.                            |
| Graviton2 (Lambda-like) | `c6g.2xlarge` | none               | 16 GB RAM        | $0.27 | **Proxy for AWS Lambda hardware.** Lambda `arm64` runs on Graviton2 at ~6 vCPU equivalent at 10 GB memory — `c6g.2xlarge` (8 vCPU, 16 GB) approximates the steady-state compute. See "Lambda caveats" below. |

### Models for Part 1

Only models that fit on the smallest VRAM in the matrix (24 GB on `g6.xlarge`). Confirm
the exact set before launching:

- `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`
- `StrandsAgents/strands-decider-E2B-gemma4-v1-2610`
- Any additional ≤ ~7B checkpoints TBD.

Models that do **not** fit on 24 GB are deferred to Part 2.

### Lambda caveats (why `c6g` is a *proxy*, not the real thing)

The `c6g.2xlarge` row answers the CPU-perf question for a Lambda deployment, but a real
Lambda deployment has constraints a steady-state EC2 benchmark cannot measure:

- **Cold start** — first-invocation latency depends on container image size and init.
- **Memory ceiling: 10 GB**. Weights + runtime must fit under this.
- **Container image size: 10 GB uncompressed** cap.
- **15-minute timeout**.
- **Memory-sliced CPU**: Lambda gives proportional vCPU to memory; `c6g.2xlarge` gives
  a full 8 vCPUs, so treat the number as an *upper bound* on Lambda warm-path perf.

Record the `c6g.2xlarge` row with a note explaining these caveats; do not call it
"Lambda performance" in any headline.

### Fits matrix (Part 1)

Fit assumes fp16 weights + reasonable KV cache + runtime overhead. ✅ comfortable, ⚠️
tight / needs quantization, ❌ won't fit.

| Model    | g6.xlarge (24 GB) | g6e.xlarge (48 GB) | trn1.2xlarge (32 GB) | c7i.2xlarge (16 GB RAM) | c6g.2xlarge (16 GB RAM) |
|----------|-------------------|--------------------|-----------------------|--------------------------|--------------------------|
| 2B       | ✅                | ✅                 | ✅                    | ✅                       | ✅                       |
| E2B      | ✅                | ✅                 | ✅                    | ✅                       | ✅                       |
| ~7B      | ✅ (fp16)         | ✅                 | ✅                    | ⚠️ (int8 only)           | ⚠️ (int8 only)           |

Any model that doesn't land ✅ on `g6.xlarge` moves to Part 2.

---

## Part 2 — full-size sweep (incl. 31B) on larger instances

### Memory requirements for a 31B model

| Precision | Weights  | Needed VRAM / RAM (weights + KV + runtime) |
|-----------|----------|---------------------------------------------|
| fp16      | ~62 GB   | ~75–80 GB                                   |
| int8      | ~31 GB   | ~40 GB                                      |
| int4      | ~16 GB   | ~22–24 GB (tight)                           |

### Instance matrix

Larger variants of the same families used in Part 1 (so results compose), plus a
single P-series row for the H100 ceiling.

| Family                | Instance            | Accelerator        | VRAM / RAM            | ~$/hr | Rationale                                                                     |
|-----------------------|---------------------|--------------------|-----------------------|-------|-------------------------------------------------------------------------------|
| Nvidia L4 (multi-GPU) | `g6.12xlarge`       | 4× L4              | 4 × 24 = 96 GB VRAM   | $4.60 | Scales up the single-L4 story; tensor-parallel to fit 31B fp16.               |
| Nvidia L40S (multi-GPU) | `g6e.12xlarge`    | 4× L40S            | 4 × 48 = 192 GB VRAM  | $10.49 | Comfortable fp16 fit; useful comparison to multi-L4 and single H100.         |
| AWS Trainium          | `trn1.32xlarge`     | 16× Trainium       | 512 GB HBM            | ~$21.50 | Full-Neuron fit for 31B; expensive — may limit to short runs.               |
| Intel CPU (AMX)       | `c7i.24xlarge`      | none               | 192 GB RAM            | $4.28 | Fits 31B int8 on CPU; shows CPU scaling at the top of the family.             |
| Graviton3 (Arm scale) | `c7g.16xlarge`      | none               | 128 GB RAM            | $2.32 | Larger Arm box — fits 31B int8, also informs whether Graviton scales usefully. (Graviton2 only goes to `c6g.16xlarge` / 128 GB, equivalent sizing — pick one.) |
| **Nvidia H100**       | **`p5.48xlarge`**   | **8× H100**        | **8 × 80 = 640 GB**   | **~$98** | Absolute ceiling. **Book via EC2 Capacity Block, not on-demand** — a 1- or 2-hour prepaid window is the right pattern. Fits any model at any precision trivially. |

Note on H100: there is no smaller P5 SKU on AWS (`p5.48xlarge` is the only size). Use a
Capacity Block — 1 hour prepaid is the campaign-friendly pattern.

### Models for Part 2

Everything that didn't fit on `g6.xlarge`, including the 31B. Confirm the set before
launching:

- 31B checkpoint (name TBD)
- Any other `>7B` models the Part 1 fits matrix couldn't accommodate.

### Fits matrix (Part 2, 31B model)

| Precision | g6.12xlarge (96 GB) | g6e.12xlarge (192 GB) | trn1.32xlarge (512 GB) | c7i.24xlarge (192 GB RAM) | c7g.16xlarge (128 GB RAM) | p5.48xlarge (640 GB) |
|-----------|---------------------|-----------------------|------------------------|----------------------------|---------------------------|----------------------|
| fp16      | ⚠️ (TP=4 tight)     | ✅                    | ✅                     | ⚠️ (CPU, slow)             | ❌                        | ✅                   |
| int8      | ✅                  | ✅                    | ✅                     | ✅                         | ✅                        | ✅                   |
| int4      | ✅                  | ✅                    | ✅                     | ✅                         | ✅                        | ✅                   |

---

## EC2 provisioning plan

Per instance type, create an environment directory and a long-lived instance for the
duration of the campaign (terminate when done — **do not purchase Reserved Instances**
unless the user explicitly asks). For `p5.48xlarge`, use an **EC2 Capacity Block**
instead of on-demand. Each instance:

- **AMI**: AWS Deep Learning AMI (CUDA 12.x) for Nvidia; Neuron DLAMI for Trn1;
  Amazon Linux 2023 for CPU-only (both x86 and arm64 variants).
- **Subnet**: private subnet, SSM-reachable; **no public IP, no SSH ingress**.
- **Security group**: egress-only; no inbound rules. (Benchmark client lives on the
  same host as the server — closed-loop, local HTTP only.)
- **IAM role**: SSM managed-core + read/write to a scoped artifact bucket
  (`s3://strands-decider-perf-eval-<acct>/`) used to ship `manifest.json`,
  `summary.json`, `summary.csv`, and PNGs back.
- **Storage**: 200 GB gp3 root (model weights can be tens of GB each). Part 2 bumps
  to 500 GB for the 31B checkpoint.
- **Tags**: `Project=strands-decider-perf`, `Owner=<user>`, `AutoStop=true`,
  `Environment=experiment`.

**Lifecycle policy**: stop (not terminate) instances between runs so we keep the
provisioned config; terminate at campaign end. Add a daily cron or EventBridge rule to
stop any `AutoStop=true` instance idle > 2 hours as a cost guard. Capacity-Block
instances run through their window and self-terminate.

## Run workflow per cell

For each `(model, instance_type)`:

1. Start the instance (`aws ec2 start-instances …`).
2. Via SSM, sync the committed Git revision of this branch to the host.
3. On the host, write `benchmark/environments/<instance_type>/environment.yaml` with the
   model list, managed `strands-decider serve` lifecycle, and `pricing.hourly_usd`.
4. **Smoke**: `python -m benchmark.runner run <instance_type> <model> --smoke`. Inspect
   calibration, zero failures, plausible latency.
5. **Standard run**: `python -m benchmark.runner run <instance_type>`. First run becomes
   baseline for that `(instance_type, model)` pair.
6. Pull artifacts to S3; mirror into `results/runs/<date>/` on this branch.
7. Append a flat row to `results/summary.csv`.
8. Stop the instance.

Local per-host benchmarking, not the SageMaker/Lambda path, so
`scripts/run_on_ec2.py` is not used here — it is for a load-generator calling a remote
endpoint. We will write a small `results/run_cell.sh` helper for start / sync / run /
collect / stop.

## Cross-instance aggregation

After every cell completes, regenerate `results/summary.csv` from each env's
`summary.json`. A separate `results/compare.md` will render the ranking (peak RPS,
concurrency-1 p50, $/1M decisions) per model across instances, split by Part 1 /
Part 2. That ranking is **our** analysis — not an output of `benchmark.runner compare`,
which refuses cross-env compares by design.

## Cost control

Part-1 campaign (rough, single-pass, both models):
- 5 instances × ~1.5 hr runtime × avg $0.93/hr = **~$7**. Trivial.

Part-2 campaign (rough, 31B model, short runs):
- 5 non-P5 instances × ~2 hr avg × avg $8.50/hr = ~$85.
- `p5.48xlarge` via Capacity Block: 1 hr × $98 = $98.
- **Part-2 total: ~$180–220.**

Guards:
- Pre-run cost estimate per cell in a PR / commit message before starting it.
- Hard per-day campaign cap (proposed: **$300/day** to accommodate a Part-2 day).
- Instances tagged `AutoStop=true` and swept by a Lambda/EventBridge stop rule.
- Review spend daily via Cost Explorer filter on `Project=strands-decider-perf`.

## Approvals required from the user before anything launches

1. Final model lists for Part 1 and Part 2 (including the 31B checkpoint name).
2. Final instance lists for Part 1 and Part 2 (strike rows above or add families).
3. Region confirmation (`us-west-2`?).
4. Daily budget cap (proposed $300/day).
5. Confirmation we are launching **on-demand (and Capacity Block for `p5`), not
   purchasing Reserved Instances**.
6. Service-quota check per family — especially `p5.48xlarge` (commonly 0 by default),
   `g6e` (often low), `trn1.32xlarge` (needs approval).

## Open questions

- Which 31B checkpoint name and revision?
- Multi-GPU: for Part 2 should the server use tensor-parallel (`--device-map`) on
  `g6.12xlarge`/`g6e.12xlarge`, or expect a sharded model? One env per TP config.
- Reporting cadence — nightly? per-cell commit?
- For the Lambda proxy on `c6g`: do you want a separate "real Lambda" follow-up to
  measure cold start + packaging, or is the steady-state number enough?
