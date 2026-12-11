# HOWTO — run one (model, instance) cell end-to-end

Audience: a sibling sub-agent running one Part 1 cell against a different
instance type. The canary that produced this file ran `g6.xlarge` + the 2B qwen
model; four more cells (`g6e.xlarge`, `trn1.2xlarge`, `c7i.2xlarge`,
`c6g.2xlarge`) share the same recipe but vary the places called out in the
"What to adapt vs. copy verbatim" section at the bottom.

The script `results/scripts/run_cell.sh` is the mechanical form of these
instructions. Read this file first to understand what it does and why; use the
script when you want to hit the button. If you depart from the script, update
both.

## 0. Preconditions

* Working directory is a clean worktree of this repo on branch
  `perf/model-instance-eval`. All commits produced here stay on that branch.
* Your Capacity Reservation (CR) for the target instance exists and is `active`
  with `InstanceMatchCriteria=targeted`. Confirm:
  ```sh
  aws ec2 describe-capacity-reservations --region <REGION> \
    --capacity-reservation-ids <CR_ID> \
    --query 'CapacityReservations[0].{State:State,Avail:AvailableInstanceCount,AZ:AvailabilityZone}'
  ```
* Reserved IDs/AZs are tracked in `results/reservations.md`. Pin the client's
  AZ to the server's AZ so network latency is intra-AZ.
* AWS credentials refreshed in the current shell:
  ```sh
  ada credentials update --account 905418241359 --role Admin --once
  aws sts get-caller-identity   # expect Arn ends in /Admin/<alias>
  ```

## 1. Reusable AWS fixtures (already created by the canary — don't recreate)

Created once by the canary and reused across cells:

| Resource | Name / ID | Notes |
|---|---|---|
| IAM role | `strands-decider-perf-bench-role` | trusts `ec2.amazonaws.com`; attached `AmazonSSMManagedInstanceCore`, `AmazonS3FullAccess` |
| Instance profile | `strands-decider-perf-bench-profile` | binds the above role |
| Security group | `strands-decider-perf-bench-sg` (us-east-1 default VPC) | ingress TCP/8000 from itself; attach to both server and client |
| S3 bucket | `strands-decider-perf-bench-905418241359` | us-east-1 |

If your cell is in a different region (e.g. `ap-northeast-1` for `g6e.xlarge`),
you need region-local versions. The script creates the SG on first use, but
the IAM role/profile is global, and the S3 bucket is regional — you should
create a sibling bucket in that region (reuse the name pattern, suffix
`-tokyo` or similar) and change `BUCKET=` in `server-bootstrap.sh` /
`client-bootstrap.sh` accordingly.

## 2. Upload the source tarball

The runner doesn't need GitHub — it reads from S3 to pin an exact code state:

```sh
git archive --format=tar HEAD | gzip > /tmp/sd.tgz
aws s3 cp /tmp/sd.tgz s3://strands-decider-perf-bench-905418241359/code/strands-decider-HEAD.tar.gz
```

Do this once per campaign, right before launching cells. If you commit between
cells and want the updated code picked up, re-upload.

## 3. Resolve AMIs

```sh
SERVER_AMI=$(aws ssm get-parameter --region <REGION> \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query 'Parameter.Value' --output text)
CLIENT_AMI=$(aws ssm get-parameter --region <REGION> \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-6.1-x86_64 \
  --query 'Parameter.Value' --output text)
```

`SERVER_AMI` already has the NVIDIA driver, CUDA toolkit, and uv dependencies
you need. `CLIENT_AMI` is AL2023 x86_64 — small, cheap, no GPU.

Notes for non-GPU server rows:

* `c7i.2xlarge`, `c6g.2xlarge`: use the AL2023 AMI for the server too. Skip
  `--extra cuda` and the `causal-conv1d` step — install only `--extra benchmark`
  and no extra for `--device cpu`. Update `server-bootstrap.sh` accordingly.
* `trn1.2xlarge`: use the Neuron AMI (`/aws/service/neuron/.../latest/ami-id`)
  and follow the strands-decider Neuron docs for how to wire the backend. The
  benchmark plumbing is identical from the client's perspective.
* `c6g.2xlarge` is Graviton (ARM64); use the ARM64 AL2023 AMI
  (`/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-6.1-arm64`).

## 4. Launch server + client

Same AZ, into the CR, with both in the same security group:

```sh
# server into the CR:
aws ec2 run-instances --region <REGION> \
  --image-id $SERVER_AMI --instance-type g6.xlarge \
  --subnet-id <DEFAULT_SUBNET_IN_AZ> \
  --security-group-ids sg-... \
  --iam-instance-profile Name=strands-decider-perf-bench-profile \
  --capacity-reservation-specification CapacityReservationTarget={CapacityReservationId=<CR_ID>} \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg},{Key=Name,Value=sd-bench-server-g6.xlarge},{Key=Role,Value=server}]'

# client, on-demand, same AZ, no CR:
aws ec2 run-instances --region <REGION> \
  --image-id $CLIENT_AMI --instance-type c7i.xlarge \
  --subnet-id <DEFAULT_SUBNET_IN_AZ> \
  --security-group-ids sg-... \
  --iam-instance-profile Name=strands-decider-perf-bench-profile \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=50,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg},{Key=Name,Value=sd-bench-client-c7i.xlarge},{Key=Role,Value=client}]'
```

Wait for `instance-running` AND for SSM to show both `PingStatus=Online` in
`ssm describe-instance-information`.

## 5. Bootstrap the server

Via `aws ssm send-command AWS-RunShellScript`. The script (uploaded to
`s3://<bucket>/scripts/server-bootstrap.sh`) does:

```sh
# ubuntu user (DL AMI)
curl -LsSf https://astral.sh/uv/install.sh | sh                            # ~/.local/bin/uv
mkdir -p /home/ubuntu/strands-decider
aws s3 cp s3://.../code/strands-decider-HEAD.tar.gz /tmp/sd.tgz
tar -xzf /tmp/sd.tgz -C /home/ubuntu/strands-decider
cd /home/ubuntu/strands-decider
uv sync --extra cuda --extra benchmark
uv pip install causal-conv1d --no-build-isolation      # CUDA C++ compile — slow (~3-5 min)
nohup uv run strands-decider serve <MODEL> \
      --host 0.0.0.0 --port 8000 > ~/sd-server.log 2>&1 &
```

Track the SSM invocation's `CommandId` and poll
`aws ssm get-command-invocation`. Expect ~8-12 min on `g6.xlarge`: uv sync
is fast (<2 min), the big chunks are `pip install torch` (preinstalled in
`uv sync` so free) and the `causal-conv1d` C++ compile against CUDA.

## 6. Bootstrap the client

Smaller — just the lightweight benchmark project (no torch, no CUDA):

```sh
dnf install -y git tar gzip gcc python3.11 python3.11-devel
curl -LsSf https://astral.sh/uv/install.sh | sh
aws s3 cp s3://.../code/strands-decider-HEAD.tar.gz /tmp/sd.tgz
tar -xzf /tmp/sd.tgz -C /home/ec2-user/strands-decider
cd /home/ec2-user/strands-decider
uv sync --project benchmark
```

Takes ~90 seconds.

## 7. Wait for `/health`

From the client (so you also prove the SG/routing works):

```sh
for i in $(seq 1 120); do
  curl -fsS http://<SERVER_PRIVATE_IP>:8000/health && exit 0
  sleep 10
done
```

The server's `/health` only comes up after the model has finished loading from
HF Hub. Expect ~2-4 min on `g6.xlarge` for the 2B model on first pull; the HF
cache persists in `~/.cache/huggingface/` so subsequent runs on a reused
instance are faster.

## 8. Install `environment.yaml` on the client

The benchmark runner looks under
`benchmark/environments/<env-name>/environment.yaml`. That directory is
gitignored, so write it on the client only:

```yaml
name: g6.xlarge-us-east-1d
models:
  - StrandsAgents/strands-decider-2B-qwen3.5-v1-2610
endpoint: http://<SERVER_PRIVATE_IP>:8000
timeout_s: 300
lifecycle:
  type: external
pricing:
  hourly_usd: 0.8048    # the server instance hourly on-demand price in its region
```

`timeout_s: 300` is important — the first throughput point at concurrency 32
is substantially slower than smoke and will trip the default 120 s timeout
on smaller GPUs.

## 9. Run the benchmarks

Via one SSM invocation per command — smoke, then standard:

```sh
cd /home/ec2-user/strands-decider
PYTHONPATH=src uv run --project benchmark python -m benchmark.runner run \
  g6.xlarge-us-east-1d StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --smoke

PYTHONPATH=src uv run --project benchmark python -m benchmark.runner run \
  g6.xlarge-us-east-1d StrandsAgents/strands-decider-2B-qwen3.5-v1-2610
```

Artifacts land under:

```
benchmark/environments/g6.xlarge-us-east-1d/runs/<model-slug>/
  manifest.json
  summary.json
  summary.csv
  throughput-vs-concurrency.png
  latency-vs-input-length.png
  smoke/
```

The first standard run becomes the baseline. If you re-run on the same host,
later standard runs land in `candidate/` and you compare with
`benchmark.runner compare`.

## 10. Pull artifacts back and record the run

On the client:

```sh
cd /home/ec2-user/strands-decider/benchmark/environments/<env>
tar -czf /tmp/artifacts.tgz runs
aws s3 cp /tmp/artifacts.tgz s3://.../artifacts/<run-label>.tgz
```

On your laptop:

```sh
mkdir -p results/runs/<YYYY-MM-DD>/<run-label>
aws s3 cp s3://.../artifacts/<run-label>.tgz /tmp/a.tgz
tar -xzf /tmp/a.tgz -C results/runs/<YYYY-MM-DD>/<run-label> --strip-components=1
```

Then:

* Write `results/runs/<YYYY-MM-DD>/<run-label>.json` matching
  `results/runs/_schema.json` — see this canary's file for the shape.
* Append one row to `results/summary.csv` for the standard run.

## 11. Tear down

```sh
aws ec2 terminate-instances --region <REGION> --instance-ids $SERVER_ID $CLIENT_ID
```

Do **not** cancel the Capacity Reservation — the operator wants the pool held
for later runs. Leave the IAM role, instance profile, S3 bucket, and SG;
future cells reuse them.

## Gotchas

### Gotcha 1 — `strands-decider serve` defaults to loopback
`strands-decider serve <MODEL>` with no `--host` binds `127.0.0.1`, so the
client in another instance gets `connection refused`. Always pass
`--host 0.0.0.0 --port 8000`. Builder-security: this is intentional for the
canary (private subnet, SG limited to a single peer on 8000); if you're ever
tempted to open 8000 to the internet, don't — add Midway/SigV4 instead.

### Gotcha 2 — `causal-conv1d` is intentionally missing from `--extra cuda`
The `cuda` extra only installs `flash-linear-attention`. `causal-conv1d`
compiles C++/CUDA against the local toolkit and must be installed as a
separate step with `--no-build-isolation`. On the DL Base GPU Ubuntu AMI
this compile takes 3-5 minutes. If you skip it, the server crashes on the
first request with an ImportError inside Gated DeltaNet.

### Gotcha 3 — `benchmark/environments/` is gitignored
Don't try to add the environment file to the branch. Write it on the client,
and copy the generated `runs/` out of that directory into
`results/runs/<date>/` before commiting.

### Gotcha 4 — `timeout_s: 120` (the default) trips at high concurrency
On `g6.xlarge`, a single throughput request at concurrency 32 can exceed
120 s. Raise `timeout_s` to 300 in the environment file.

### Gotcha 5 — `targeted` CRs need the explicit `CapacityReservationTarget`
All Part 1 CRs are `InstanceMatchCriteria=targeted`. If you omit
`--capacity-reservation-specification CapacityReservationTarget={...}`
you'll get `InsufficientInstanceCapacity` even though the CR has slack,
because open launches don't consume targeted reservations.

### Gotcha 6 — `uv run --project benchmark` from the repo root
The benchmark subproject lives at `benchmark/pyproject.toml`. Running from a
different directory, or without `--project benchmark`, picks up the root
project (which pulls in torch+CUDA and takes >1 GB extra). Always run from
the repo root with `--project benchmark`, and set `PYTHONPATH=src` so the
runner can import `strands_decider` for tokenizer construction.

### Gotcha 7 — SSM output is truncated at 2500 bytes in `get-command-invocation`
For bootstrap failures, the full output is in CloudWatch Logs (if you
enabled it) or on the box under `/var/log/sd-server-bootstrap.log` and
`/home/ubuntu/sd-server.log`. Tail those via a second SSM command.

## What to adapt vs. copy verbatim

Copy verbatim:

* IAM role / instance profile / SG name / S3 bucket name.
* Tag set: `Project=strands-decider-perf`, `Owner=ncclegg`.
* Benchmark commands and smoke-then-standard ordering.
* `environment.yaml` shape; the `name` can be anything but must be unique per
  cell.

Adapt per cell:

* `INSTANCE_TYPE`, `AZ`, `CR_ID`, `REGION` — from `results/reservations.md`.
* `SERVER_AMI` — DL Base GPU for Nvidia (`g6*`, `g6e*`), Neuron for `trn1*`,
  AL2023 x86_64 or arm64 for CPU rows. Change the SSM parameter name.
* `--extra cuda` and the `causal-conv1d` install — only for Nvidia GPU rows.
  Drop both for CPU/ARM rows; use the Neuron-specific extras for `trn1`.
* `pricing.hourly_usd` — on-demand price for the server instance in its
  region. `g6e.xlarge` in `ap-northeast-1` is ~$2.24 (Tokyo premium), not the
  us-east-1 number.
* `CLIENT_INSTANCE_TYPE` — `c7i.xlarge` works in x86 regions; for an ARM-only
  AZ pair, use `c7g.xlarge`. For Tokyo, confirm `c7i.xlarge` capacity is
  available on-demand before you launch.
* `results/summary.csv` row: `instance_type`, `accelerator`, and the metric
  columns from the new `summary.json`.

## One-shot form

Once you've read this, you can drive the whole thing with:

```sh
./results/scripts/run_cell.sh \
  <instance_type> <az> <cr_id> <model_id> <region>
```

The script enforces the same recipe and is the authoritative executable
summary of this HOWTO. If you need to change the recipe, change both.

## Multi-region addendum

Written after the Tokyo (`ap-northeast-1`) `g6e.xlarge` cell. Follow this when
a cell's region is anything other than `us-east-1`.

### A1. Create a region-local S3 bucket (one-time per region)

The source tarball, bootstrap scripts, environment config, and artifact
uploads should all live in-region to keep SSM commands fast and cheap. Name
pattern: `strands-decider-perf-bench-<region>-<account>`.

```sh
REGION=ap-northeast-1
BUCKET="strands-decider-perf-bench-${REGION}-905418241359"
aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" \
  --create-bucket-configuration "LocationConstraint=$REGION"
aws s3api put-public-access-block --bucket "$BUCKET" \
  --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket "$BUCKET" \
  --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3api put-bucket-tagging --bucket "$BUCKET" \
  --tagging 'TagSet=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg}]'
```

Upload `code/strands-decider-HEAD.tar.gz`, and region-local copies of
`scripts/server-bootstrap.sh` and `scripts/client-bootstrap.sh` that
reference `$BUCKET` instead of the us-east-1 bucket name.

### A2. IAM role: nothing to do

`strands-decider-perf-bench-role` has the AWS-managed `AmazonS3FullAccess`
policy attached (not a scoped inline policy), so it already permits R/W to
any S3 bucket in any region from any instance that assumes it. If a future
hardening pass replaces that policy with a scoped inline policy, add each
region's bucket ARN to the `Resource` list rather than removing us-east-1.

### A3. Security group: created per region

SGs are regional. The script's auto-creation path works — or create it
explicitly in the region's default VPC with the same name
(`strands-decider-perf-bench-sg`) and the same self-ingress on TCP 8000.

### A4. AMI resolution is region-local

SSM public parameters resolve per region:

```sh
SERVER_AMI=$(aws ssm get-parameter --region "$REGION" \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query 'Parameter.Value' --output text)
CLIENT_AMI=$(aws ssm get-parameter --region "$REGION" \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-6.1-x86_64 \
  --query 'Parameter.Value' --output text)
```

Tokyo `g6e.xlarge` cell resolved to:
`SERVER_AMI=ami-0328e751477a9af88`, `CLIENT_AMI=ami-0c585fa95a64efcd4`.

### A5. Pricing is region-local

`g6e.xlarge` on-demand Linux in Tokyo is **$2.699/hr** per the Pricing API
(not the ~$2.24/hr estimate in the briefing). Verify before writing
`environment.yaml`:

```sh
aws pricing get-products --region us-east-1 --service-code AmazonEC2 \
  --filters 'Type=TERM_MATCH,Field=instanceType,Value=<TYPE>' \
            'Type=TERM_MATCH,Field=location,Value=<LOCATION_NAME>' \
            'Type=TERM_MATCH,Field=operatingSystem,Value=Linux' \
            'Type=TERM_MATCH,Field=tenancy,Value=Shared' \
            'Type=TERM_MATCH,Field=preInstalledSw,Value=NA' \
            'Type=TERM_MATCH,Field=capacitystatus,Value=Used'
```

The Pricing API endpoint lives in `us-east-1` regardless of the target
region; use the `location` filter (e.g. `Asia Pacific (Tokyo)`) to pick the
region whose price you want.

### A6. Running the script against a non-us-east-1 region

`run_cell.sh` hard-codes `BUCKET="strands-decider-perf-bench-${ACCOUNT}"`
(the us-east-1 bucket) and passes it into the bootstrap SSM commands. For a
different region, either:

* Override: `AWS_ACCOUNT=<account> BUCKET=strands-decider-perf-bench-<region>-<account> ./run_cell.sh ...` — note the script does NOT currently honour `BUCKET` from the env; a small patch is wanted to make it do so.
* Or run the steps by hand (what the Tokyo cell did) and dispatch SSM
  commands that reference the regional bucket directly.

If you patch `run_cell.sh`, also teach `server-bootstrap.sh` and
`client-bootstrap.sh` to take the bucket name as an argument; today the
Tokyo copies hard-code the Tokyo bucket.

### A7. `benchmark/environments/<env>` naming

The Tokyo cell used `name: g6e.xlarge-ap-northeast-1a`. Including the AZ in
the env name keeps it unique across any future multi-region cells and makes
the summary CSV self-documenting.

### A8. Surprise: `strands-decider-E2B-gemma4-v2-2611` is NOT gated

The briefing anticipated a HF 401 for the gemma4 E2B model. On
2026-12-09 it downloaded and served without any `HF_TOKEN` — the
StrandsAgents org has published the weights as public. Treat the "expect
401" line in future briefings as stale.

## CPU addendum

Written after the `c7i.2xlarge` (Sapphire Rapids, AMX, 8 vCPU, 16 GB) cell in
`us-east-1a`. Follow this when a cell has no GPU/Neuron accelerator.

### C1. Use the AL2023 AMI (default kernel), not the DL AMI

Resolve with the SSM public parameter
`/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64`
(for x86) or the `arm64` sibling for Graviton. The DL GPU AMI is wasted
EBS/boot overhead and the Deep Learning kernel brings a driver stack we
would never use.

### C2. `--extra cuda` and `causal-conv1d` must both be dropped

The CPU path runs the Gated DeltaNet convolution through
`strands_decider.cpu_kernels` — no Triton, no causal-conv1d compile.
`uv sync --extra benchmark` is the full server-side install; it finishes in
<2 min on a cold instance.

### C3. v1 checkpoints reject `--dtype` on the CLI

The briefing suggested `--dtype bfloat16` to halve the 2B model's RAM
footprint. The server crashes at startup with:

```
Invalid value: --dtype is not supported for v1 model checkpoints
```

The v1 model loads in its native float16/bfloat16 (as stored in the HF
safetensors), which for `strands-decider-2B-qwen3.5-v1-2610` sits around
**8.7 GB resident** on `c7i.2xlarge` with the KV cache attached. That is
fine on 16 GB RAM in the single-process server configuration tested — no
OOM observed through concurrency 16. Launch with just:

```
strands-decider serve <MODEL> --host 0.0.0.0 --port 8000 --device cpu
```

If a future v2 checkpoint accepts `--dtype`, consider forcing bfloat16 on
`c7i.2xlarge` / `c6g.2xlarge`-class boxes, but it is not needed today.

### C4. Model load time on CPU is ~4 minutes

The `/health` endpoint on the cold `c7i.2xlarge` came up ~260 s after the
server process started. Budget 300 s for the health poll.

### C5. Throughput is a flat 0.45–0.47 RPS up through concurrency 16

The CPU is single-stream — concurrency 4 is actually **slower** than
concurrency 1 (0.39 vs 0.46 RPS) because the server has no CUDA batching
and each request only trades latency for queue depth. Plan a standard
preset run at ~40 min of wall clock.

### C6. Concurrency 32 fails 100% at the client timeout_s = 600

At concurrency 32 on the 2B model, the per-request latency climbs past the
client-side `timeout_s: 600` and all 64 requests in both repetitions are
reported as failures. This is not a server crash — the server stays up
and continues to serve successful requests afterwards — it is the
closed-loop benchmark hitting the client's deadline. You have three
options, in order of cost:

1. Accept the result and commit the run. The benchmark runner tolerates
   a per-concurrency failure-rate ceiling as long as lower concurrencies
   are clean. `cost_per_1m_decisions_usd` and peak RPS are reported from
   concurrency 16.
2. Raise `timeout_s` to e.g. `1800` to let concurrency 32 complete; adds
   ~15 min to the run.
3. Shorten the standard preset to stop at concurrency 16 for CPU rows.

The canary chose option 1.

### C7. Use the standard client bootstrap verbatim

`client-bootstrap.sh` already targets AL2023 (`dnf install`, `ec2-user`), so
the CPU variant only needs a new *server* bootstrap. The CPU server
bootstrap lives at `s3://strands-decider-perf-bench-905418241359/scripts/server-bootstrap-cpu.sh`
— it takes `(MODEL_ID, DTYPE)` but **ignores** the dtype argument for v1
checkpoints (see C3). Re-upload it if you tweak the recipe.

## arm64 (Graviton) addendum

Written after the `c6g.2xlarge` (Graviton2 / Neoverse-N1, 8 vCPU, 16 GB) cell
in `us-east-1a`. Complements the CPU addendum above; follow both when the
cell is an ARM CPU.

### G1. AMI

The parameter from the briefing works verbatim:

```sh
aws ssm get-parameter --region us-east-1 \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 \
  --query 'Parameter.Value' --output text
# → ami-0b8bfede19f8da7aa  (AL2023 arm64, kernel 6.18.65)
```

Use the **same** arm64 AMI for the client when you pick a `c7g.*` client —
the existing `client-bootstrap.sh` is arch-agnostic (`dnf`, `python3.11`,
`uv sync --project benchmark`) so no client-side changes are needed.

### G2. pip / uv finds every wheel on PyPI — no source builds

`uv sync --extra benchmark` on `c6g.2xlarge` pulls Linux aarch64 manylinux
wheels for every dep, including `torch==2.7.x`, `torchvision==0.22.x`,
`transformers`, `tokenizers`, `safetensors`, `pillow`, and `numpy`. No
wheel fell through to a from-source compile. The install finished in
<3 min.

One throwaway stderr line shows up in benchmark output and is harmless on
arm64:

```
[transformers] PyTorch was not found. Models won't be available ...
```

This is printed by `transformers` when imported without torch in the
*client* venv (the benchmark subproject does not depend on torch). The
server venv has torch installed and runs normally.

### G3. Warm-up is slower than x86 CPU (~550 s vs ~260 s)

Graviton2 is a Neoverse-N1 core — no SVE, no SVE2, no AMX. The 2B qwen3.5
model loads from HF Hub, runs its warm-up decoder pass on CPU, and reports
`/health=200` about **550 s** after the server process starts on a cold
box (vs. ~260 s on `c7i.2xlarge`). Budget 600–800 s for the health poll on
Graviton2. Later cells on Graviton3 (`c7g`, `c8g`) should be faster — the
Neoverse-V1/V2 cores have SVE/SVE2 that PyTorch's oneDNN backend will use.

### G4. Set `timeout_s: 900` — c=32 then passes cleanly

The briefing's recommendation stands: at `timeout_s: 900`, concurrency 32
on this cell **passed 0% failures** (p50 112 s, p95 132 s per request).
The sibling CPU cell on `c7i.2xlarge` ran with `timeout_s: 600` and saw
100% failures at c=32 (CPU addendum C6) — the extra headroom at 900 s
clears it on the slower Graviton2 too.

### G5. Throughput scales modestly with concurrency on arm64

Unlike `c7i.2xlarge` (where c=4 is *slower* than c=1), `c6g.2xlarge` shows
monotonic (small) RPS gain with concurrency:

| Concurrency | RPS    | p50 ms   |
|-------------|--------|----------|
| 1           | 0.2026 | 4 930    |
| 4           | 0.215  | 18 328   |
| 16          | 0.2653 | 52 431   |
| 32          | 0.2694 | 112 243  |

The server's token-batched prefill wins a little from concurrency up to
c=16, then flattens. For a Lambda-arm64 TPS projection, use the c=1 number
(~0.20 RPS = ~5 s/request on 256 input tokens, 4 output tokens): a
Lambda arm64 worker at `strands-decider serve --device cpu` would serve
~200 requests/hour per instance.

### G6. Cost per 1M decisions on Graviton2

`$69.60` per 1M decisions at $0.27/hr, vs **$8.17** per 1M decisions on
`g6.xlarge` (L4 GPU, $0.80/hr). The L4 is ~8.5× cheaper per decision at
peak throughput; Graviton2's appeal is Lambda-arm64 steady-state parity,
not cost-efficiency. Record this cell as the Lambda hardware proxy only.

### G7. Server bootstrap script

Uploaded to
`s3://strands-decider-perf-bench-905418241359/scripts/server-bootstrap-c6g.sh`.
Differs from the x86 CPU variant in the installed toolchain
(`gcc-c++`, `make`, `python3.11-devel` — defensive; nothing actually
compiles) and is otherwise identical. Takes one positional arg (model ID)
and serves with `--device cpu`.

## arm64 + v2 (Graviton2 × gemma4 bf16) addendum

Written after the follow-up `c6g.2xlarge` cells for the two v2 gemma4
models on 2026-12-10. **Do not re-run v2 gemma4 on Graviton2.** This
cell is architecturally unsound and the two artifacts under
`results/runs/2026-12-10/c6g.2xlarge_*gemma4*` are FAIL/SKIP records,
not successful runs.

### V1. The ISA mismatch — Graviton2 has no bf16

Graviton2 is a Neoverse-N1 core. It supports fp16 (ARMv8.2-A) but
**not** bfloat16 (that lives in ARMv8.6's `BF16` extension, first
available on Neoverse-V1 / Graviton3). PyTorch 2.7's oneDNN matmul
checks for the ISA extension on every call and, on Graviton2, emits:

```
UserWarning: mkldnn_matmul failed, switching to BLAS gemm:
mkldnn_matmul bf16 path needs a cpu with bf16 support
```

and falls back to a scalar BLAS path that casts bf16→fp32 per matmul.
Measured inference under that fallback on `strands-decider-E2B-gemma4-v2`:

| State chars → input tokens | c=1 latency |
|---------------------------|-------------|
| 0 → 101                   | 13.1 s      |
| 500 → ~250                | 27.2 s      |
| 2000 → ~700               | 73.2 s      |
| 8000 → ~2700              | 314.0 s     |

(For reference, `strands-decider-2B-qwen3.5-v1` on the same CPU/instance
gets 4.9 s at 256 tokens.)

### V2. The gemma4 checkpoints only ship in bf16

`strands-decider-E2B-gemma4-v2-2611` has 1199 tensors stored in
bfloat16 (one `model.safetensors.index.json` pointing to 13 files). Two
paths at startup:

* `--dtype float32` (default). The loader casts every one of 1199
  tensors on the fly at ~6 s/tensor on Graviton2. ETA 2 h to load the
  model — not viable.
* `--dtype bfloat16`. Load completes in <1 s (`Loading weights:
  1596 it/s`) but every `nn.Linear` triggers the oneDNN BLAS fallback
  above.

`--dtype float16` is rejected by the CLI (`Invalid value: --dtype is
one of float32, bfloat16, not 'float16'`), so there is no fp16 escape.

### V3. Budget outcome

Smoke calibration completed 15 server-side 200-OK responses in
~46 min of wall clock, but the subsequent serial-latency and
concurrency-1 sweeps saw 100% client failures (`closed-loop sweep
produced no successful requests`). A full standard preset on Graviton2
would need an estimated 3-4 h per model and would still under-report
throughput because every measurement would be gated by BLAS fallback
rather than the ISA the model is tuned for. E4B (same arch, 2x the
parameters) is strictly worse.

### V4. Recommendation

* For the v2 gemma4 family on Lambda arm64 steady-state parity, run on
  **Graviton3 (`c7g.*`)** or Graviton4 (`c8g.*`). Both cores have the
  BF16 ISA extension and will take oneDNN's native bf16 kernel.
* Keep the existing `c6g.2xlarge` row for v1 qwen3.5 — qwen3.5's native
  storage dtype is fp32 (or at least loads to fp32 cleanly), so the
  ISA mismatch does not bite.
* If a future v3 ever ships a float16 checkpoint variant, revisit —
  Graviton2 has fp16 FMA.

## g6.48xlarge / multi-GPU (`--device-map auto`) addendum

Written after the Part 2 v2 sweep on `g6.48xlarge` (8x L4, 192 GB total VRAM)
in `sa-east-1a` (Sao Paulo — the only region with live on-demand capacity
after probing 20+ region/AZ combos in us-east-1, us-west-2, ca-central-1,
eu-central-1, ap-southeast-2, ap-south-1, eu-west-* and friends). The CR
`cr-07f5e795b004e862c` was created via `CreateCapacityReservation` and is
`targeted`; launches must pass `--capacity-reservation-specification
CapacityReservationTarget={CapacityReservationId=...}` to consume it.

### M1. `--device-map auto` placement is accelerate's choice, not yours

The CLI is `strands-decider serve <MODEL> --host 0.0.0.0 --port 8000
--device cuda --device-map auto`. `--device cuda` is still required —
`--device-map auto` only means "split across CUDA devices," the base
`--device` still picks the family. accelerate reports the chosen placement
in the `/health` body under `devices`:

| Model      | bf16 weights | GPUs used          | Resident GPU VRAM |
|------------|--------------|--------------------|-------------------|
| E2B (~2B)  | ~4 GB        | cuda:0,1,2 (3/8)   | ~13 GB combined   |
| E4B (~4B)  | ~8 GB        | cuda:0,1,2 (3/8)   | ~19 GB combined   |
| 12B        | ~24 GB       | cuda:0..4 (5/8)    | ~33 GB combined   |
| 26B-A4B    | ~52 GB       | cuda:0..6 (7/8)    | ~65 GB combined   |
| 31B        | ~62 GB       | cuda:0..5 (6/8)    | ~80 GB combined   |

Small models get spread across 3 GPUs regardless of fit (E2B and E4B
would each fit on one L4; accelerate still picks 3). The last 1-2 GPUs
stayed idle (~200 MB driver overhead) for every model in this sweep.
If your budget asks for a "single-GPU small model" comparison, don't use
`--device-map auto` — bind to one device with `--device cuda:0`
(or leave `--device-map` unset) instead.

### M2. `max_concurrency=1` caps throughput independently of GPU count

The transformers backend returns `max_concurrency: 1` for every gemma4 v2
checkpoint and does not micro-batch across concurrent requests. The result
is the same throughput plateau the single-L4 `g6.xlarge` sibling already
showed: peak RPS is reached by concurrency 4-16 and is flat from there.
Adding GPUs grows VRAM headroom (room for bigger models and more KV cache),
not throughput for a single model.

Observed peak RPS (c=1-32 sweep, 0% failures throughout):

| Model     | Peak RPS | Concurrency at peak | c=1 p50 ms | $/1k req |
|-----------|----------|---------------------|-----------:|---------:|
| E2B       | 7.01     | 1                   | 142.3      | $0.90    |
| E4B       | 5.56     | 16                  | 183.4      | $1.13    |
| 12B       | 3.52     | 4                   | 290.0      | $1.79    |
| 26B-A4B   | 2.64     | 16                  | 383.4      | $2.39    |
| 31B       | 1.34     | 4                   | 752.9      | $4.69    |

### M3. 384 GB VRAM headroom is overkill for this workload

The brief anticipated tight fit for 31B with KV cache. In practice accelerate
spread the 62 GB of weights across 6 GPUs at ~13 GB each, leaving ~10 GB
spare per GPU for KV cache, activations and the runtime. No OOM at any
concurrency through 32; no need to shorten the preset or lower `timeout_s`.
A `g6e.12xlarge` (4x L40S, 192 GB VRAM) or a `g6.24xlarge` (4x L4, 96 GB
VRAM) would likely serve this 31B model too, at ~1/2 and ~1/5 the hourly
burn respectively — the premise that you need 8x L4 for 31B gemma4 bf16
did not hold.

### M4. Transient systemd unit for the multi-model switcher

The brief's `systemd-run` pattern lets you flip models without
relaunching the host. One trap: `systemd-run --unit <name>` fails if the
previous unit still exists ("Unit sd-server.service already exists"), and
a vanilla `systemctl stop` leaves it around. Use:

```sh
sudo systemctl stop sd-server.service 2>/dev/null
sudo systemctl reset-failed sd-server.service 2>/dev/null
sleep 5
sudo systemd-run --unit sd-server --collect --service-type=exec \
  --uid=ubuntu --gid=ubuntu \
  --working-directory=/home/ubuntu/strands-decider \
  --setenv=HOME=/home/ubuntu \
  --property=StandardOutput=append:/home/ubuntu/sd-server.log \
  --property=StandardError=append:/home/ubuntu/sd-server.log \
  /home/ubuntu/.local/bin/uv run strands-decider serve <MODEL> \
    --host 0.0.0.0 --port 8000 --device cuda --device-map auto
```

`--collect` auto-removes the unit on exit so the next model gets a clean
name. `reset-failed` handles the case where the previous process crashed.
Saved ~8-10 min per model vs. relaunching the whole instance.

### M5. Multi-SSM-command contention on one client

`aws ssm send-command` is fire-and-forget; two back-to-back commands on
the same instance run concurrently, not sequentially. Dispatching
`smoke` and `standard` in one block will have them race and hit the
benchmark runner's "baseline already exists" path on `standard`. Wait for
smoke to reach `Status=Success` before dispatching standard, or combine
both into one SSM command with `&&`.

### M6. Pricing — don't assume the us-east-1 rate

`g6.48xlarge` on-demand in `sa-east-1` is **$22.69/hr** per the Pricing API
(not the $13.35 us-east-1 figure). Verify before writing
`environment.yaml.pricing.hourly_usd`:

```sh
aws pricing get-products --region us-east-1 --service-code AmazonEC2 \
  --filters 'Type=TERM_MATCH,Field=instanceType,Value=g6.48xlarge' \
            'Type=TERM_MATCH,Field=location,Value=South America (Sao Paulo)' \
            'Type=TERM_MATCH,Field=operatingSystem,Value=Linux' \
            'Type=TERM_MATCH,Field=tenancy,Value=Shared' \
            'Type=TERM_MATCH,Field=preInstalledSw,Value=NA' \
            'Type=TERM_MATCH,Field=capacitystatus,Value=Used'
```

### M7. Capacity Reservations stop billing only when CANCELLED

A CR without a running instance still bills at the full on-demand rate
until its `EndDate` or until you cancel it. After the last model,
immediately:

```sh
aws ec2 terminate-instances --region <region> --instance-ids <server> <client>
aws ec2 cancel-capacity-reservation --region <region> --capacity-reservation-id <id>
```

On a $22.69/hr g6.48xlarge in sa-east-1 a forgotten 48-hour CR costs
~$1089 even if the host is already gone. Cancel first, verify
`State: cancelled` before walking away.
