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

## Models under test

Pulled from `benchmark/environments/*/environment.yaml` examples in the repo. Confirm
the exact set before launching:

- `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`
- `StrandsAgents/strands-decider-E2B-gemma4-v1-2610`
- Additional checkpoints TBD by user.

## Candidate instance matrix

Proposed first pass. Each row is one benchmark environment. **No instance launches until
the user approves the final list and a per-run time budget.**

| Family           | Instance       | Accelerator      | $/hr (us-west-2, on-demand, approx) | Rationale                          |
|------------------|----------------|------------------|-------------------------------------|------------------------------------|
| Nvidia A10G      | `g5.xlarge`    | 1× A10G (24 GB)  | ~$1.01                              | Cheap single-GPU baseline          |
| Nvidia A10G      | `g5.2xlarge`   | 1× A10G (24 GB)  | ~$1.21                              | More host RAM / vCPU vs g5.xlarge  |
| Nvidia L4        | `g6.xlarge`    | 1× L4 (24 GB)    | ~$0.80                              | Newer gen, cheaper than g5         |
| Nvidia L40S      | `g6e.xlarge`   | 1× L40S (48 GB)  | ~$1.86                              | Bigger GPU, bigger context         |
| Nvidia H100      | `p5.48xlarge`  | 8× H100 (80 GB)  | ~$98.00                             | Ceiling for throughput             |
| AWS Inferentia2  | `inf2.xlarge`  | 1× Inferentia2   | ~$0.76                              | Cost-floor accelerator             |
| AWS Trainium     | `trn1.2xlarge` | 1× Trainium      | ~$1.34                              | Alt accelerator path (if supported)|
| CPU only         | `c7i.4xlarge`  | none             | ~$0.71                              | Baseline floor, no GPU             |

Prices are approximate — the runner reads real prices from `pricing.hourly_usd` in each
`environment.yaml`.

## EC2 provisioning plan

Per instance type, create an environment directory and a long-lived instance for the
duration of the campaign (terminate when done — **do not purchase Reserved Instances**
unless the user explicitly asks). Each instance:

- **AMI**: AWS Deep Learning AMI (CUDA 12.x) for Nvidia; Neuron DLAMI for Inf2/Trn1;
  Amazon Linux 2023 for CPU-only.
- **Subnet**: private subnet, SSM-reachable; **no public IP, no SSH ingress**.
- **Security group**: egress-only; no inbound rules. (Benchmark client lives on the
  same host as the server — closed-loop, local HTTP only.)
- **IAM role**: SSM managed-core + read/write to a scoped artifact bucket
  (`s3://strands-decider-perf-eval-<acct>/`) used to ship `manifest.json`,
  `summary.json`, `summary.csv`, and PNGs back.
- **Storage**: 200 GB gp3 root (model weights can be tens of GB each).
- **Tags**: `Project=strands-decider-perf`, `Owner=<user>`, `AutoStop=true`,
  `Environment=experiment`.

**Lifecycle policy**: stop (not terminate) instances between runs so we keep the
provisioned config; terminate at campaign end. Add a daily cron or EventBridge rule to
stop any `AutoStop=true` instance idle > 2 hours as a cost guard.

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
concurrency-1 p50, $/1M decisions) per model across instances. That ranking is **our**
analysis — not an output of `benchmark.runner compare`, which refuses cross-env
compares by design.

## Cost control

- Pre-run cost estimate per cell in a PR / commit message before starting it.
- Hard per-day campaign cap (proposed: **$200/day**) — revisit if we need `p5`.
- Instances tagged `AutoStop=true` and swept by a Lambda/EventBridge stop rule.
- Review spend daily via Cost Explorer filter on `Project=strands-decider-perf`.

## Approvals required from the user before anything launches

1. Final model list.
2. Final instance list (strike rows above or add families).
3. Region confirmation (`us-west-2`?).
4. Daily budget cap.
5. Confirmation we are launching **on-demand, not purchasing Reserved Instances**.
6. Service-quota check per family (G5/G6/P5/Inf2/Trn1 each have separate vCPU limits;
   `p5.48xlarge` quota is commonly 0 by default).

## Open questions

- Which checkpoints beyond the two listed are in scope?
- Multi-GPU: do we care about `--device-map` sharded runs on `p5.48xlarge`, or only
  single-GPU numbers? (The suite measures one server, so a sharded run is one env.)
- Reporting cadence — nightly? per-cell commit?
