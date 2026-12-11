# Part 1 — AWS Capacity Reservations

**AWS account:** `905418241359`
**Regions:** `us-east-1` (4 CRs), `ap-northeast-1` (1 CR — g6e)
**Role used:** `Admin` (Isengard)
**Reserved at:** 2026-12-09T18:28–18:29 UTC
**Hard end date:** `2026-12-11T18:28:44Z` (48 h cost cap — extend with
  `aws ec2 modify-capacity-reservation --capacity-reservation-id <id> --end-date <iso>`
  before benchmarking begins)
**Billing model:** on-demand Capacity Reservation. **These bill at the full on-demand
  hourly rate for the entire reservation window, whether an instance runs inside them
  or not.** Cancel with `aws ec2 cancel-capacity-reservation --capacity-reservation-id <id>`
  the moment a cell is done.
**Match criteria:** `targeted` — only launches that explicitly target the reservation
  id consume it. No accidental consumption.

## Reservations held

| Instance        | Reservation ID              | Region         | AZ               | Count | ~$/hr | 48-h max cost |
|-----------------|-----------------------------|----------------|------------------|-------|-------|---------------|
| `c7i.2xlarge`   | `cr-090e71174b7ccd8e6`      | us-east-1      | us-east-1a       | 1     | $0.36 | $17.28        |
| `c6g.2xlarge`   | `cr-07ad0d8a779aa3a6c`      | us-east-1      | us-east-1a       | 1     | $0.27 | $12.96        |
| ~~`trn1.2xlarge`~~ | ~~`cr-07b4020fccc34c254`~~ | us-east-1   | us-east-1f       | 1     | $1.34 | **CANCELLED** 2026-12-09 — project has no `neuron` extra (`pyproject.toml`); a run on this host would fall back to the Intel Xeon CPU side, duplicating `c7i.2xlarge` numbers at higher cost. Deferred until a Neuron backend is wired into `strands-decider serve`. |
| `g6.xlarge`     | `cr-050907d5fb684de7b`      | us-east-1      | us-east-1d       | 1     | $0.80 | $38.40        |
| `g6e.xlarge`    | `cr-0b9115b913c94a7c1`      | ap-northeast-1 | ap-northeast-1a  | 1     | ~$2.24 (Tokyo pricing) | $107.52 |

**Total: 5 reservations, ~$5.01/hr aggregate, $240.48 max exposure over the 48-h window.**
`g6e.xlarge` in Tokyo is ~20% more expensive than us-east-1 — confirm price from the
Pricing API before accepting the per-unit figure in any report.

## Not reserved

None — all 5 Part-1 instance types now have active CRs.

### Capacity search log (what it took to find `g6e.xlarge`)

| Region          | AZs attempted                                              | Result                       |
|-----------------|------------------------------------------------------------|------------------------------|
| `us-east-1`     | `1a`, `1b`, `1c`, `1d`                                     | InsufficientInstanceCapacity |
| `us-west-2`     | `2a`, `2b`, `2c`, `2d`                                     | InsufficientInstanceCapacity |
| `us-east-2`     | `2a`, `2b`, `2c`                                           | InsufficientInstanceCapacity |
| `eu-central-1`  | `1a`, `1b`, `1c`                                           | InsufficientInstanceCapacity |
| `eu-north-1`    | `1a`, `1b`                                                 | InsufficientInstanceCapacity |
| `ap-northeast-1`| `1a`                                                       | **✅ active**                |

L40S on-demand is tight globally right now — Tokyo was the first pool with slack.

## AZ / region constraints that forced the spread

- `trn1.2xlarge` is only offered in `us-east-1a` and `us-east-1f`. `1a` had no capacity.
- `g6.xlarge` had capacity in `1d` only.
- `c7i.2xlarge` and `c6g.2xlarge` landed in `1a`.
- `g6e.xlarge` had no on-demand capacity anywhere in `us-east-1`, `us-west-2`,
  `us-east-2`, `eu-central-1`, or `eu-north-1`. First slack was `ap-northeast-1a`.

The Part 1 campaign is spread across **four AZs in two regions**. For same-host
benchmarks (the only kind the suite actually produces) this is harmless; just note
that the `g6e.xlarge` row lives in Tokyo, which affects pricing and will show a
different hourly rate in the summary.

## Verify / inspect

```bash
for region in us-east-1 ap-northeast-1; do
  echo "=== $region ==="
  aws ec2 describe-capacity-reservations \
    --region "$region" \
    --filters "Name=tag:Project,Values=strands-decider-perf" "Name=state,Values=active" \
    --query 'CapacityReservations[].{Id:CapacityReservationId,Type:InstanceType,AZ:AvailabilityZone,End:EndDate}' \
    --output table
done
```

## Tokyo (`ap-northeast-1`) region-local fixtures

Created 2026-12-09 for the `g6e.xlarge` cell. These persist for future g6e runs
(do not delete during normal cell cleanup):

| Resource          | Name / ID                                                       | Notes |
|-------------------|------------------------------------------------------------------|-------|
| S3 bucket         | `strands-decider-perf-bench-ap-northeast-1-905418241359`         | Encrypted, public-access-blocked, in `ap-northeast-1` |
| Security group    | `strands-decider-perf-bench-sg` (`sg-051edafd33d819d10`)         | Default VPC `vpc-0e6627c26572f4d64`, self-ingress on TCP 8000 |
| IAM role/profile  | `strands-decider-perf-bench-role` / `-profile`                   | Global — reused as-is; `AmazonS3FullAccess` already covers the Tokyo bucket, no scoped-policy update needed |
| Server AMI        | `ami-0328e751477a9af88`                                          | DL Base GPU OSS Ubuntu 22.04 (Tokyo) |
| Client AMI        | `ami-0c585fa95a64efcd4`                                          | AL2023 x86_64 (Tokyo) |
| Default subnet    | `subnet-0048662b123c16f22`                                       | `ap-northeast-1a` |
| S3 bucket objects persisted | `code/strands-decider-HEAD.tar.gz`, `scripts/server-bootstrap.sh`, `scripts/client-bootstrap.sh` | Cell-specific `config/` and `artifacts/` prefixes cleaned after the run |

Verified Tokyo on-demand pricing for `g6e.xlarge` via Pricing API on 2026-12-09:
**$2.699/hr** Linux Shared — higher than the ~$2.24 estimate in the briefing.

## `g6.48xlarge` on-demand capacity search log (2026-12-10)

Attempted the Part 2 v2 model sweep cell on `g6.48xlarge` (8× L4, 192 GB total
VRAM) **without** a Capacity Reservation — launch on-demand per briefing. Every
AZ in every region with G/VT quota headroom returned
`InsufficientInstanceCapacity` for the on-demand `RunInstances` call.

| Region          | AZs attempted                                     | Result                       |
|-----------------|---------------------------------------------------|------------------------------|
| `us-east-1`     | `1a`, `1b`, `1c`, `1d`, `1f` (× 3 rounds, 30 s apart) | InsufficientInstanceCapacity |
| `us-west-2`     | `2a`, `2b`, `2c`, `2d`                            | InsufficientInstanceCapacity |
| `ca-central-1`  | `1a`, `1b`, `1d`                                  | InsufficientInstanceCapacity |
| `eu-central-1`  | `1a`, `1b`, `1c`                                  | InsufficientInstanceCapacity |
| `ap-southeast-2`| `2a`, `2b`, `2c`                                  | InsufficientInstanceCapacity |
| `ap-south-1`    | `1a`, `1b`                                        | InsufficientInstanceCapacity |
| `us-east-2`     | (skipped — 64 vCPU G/VT quota, `g6.48xlarge` is 192 vCPU) |                   |
| `ap-northeast-1`| (skipped — same 64 vCPU quota as above)           |                              |

`g6.48xlarge` on-demand is globally sold out at the moment — even AWS's own
hint-rotation (`"you can currently get capacity by choosing <other AZs>"`) just
bounces between AZs, all of which actually refuse. The cell cannot run without
a Capacity Reservation (operator opted out) or a different instance family.
Re-run when capacity frees up, or request an on-demand CR for g6.48xlarge
(bills for the whole window whether consumed or not).

Alternatives that remain **offered** in the regions above (not probed for live
capacity — the operator would need to approve a shape change):

* `g6e.48xlarge` — 8× L40S, 384 GB VRAM. ~$15.07/hr us-east-1. Superset of
  g6.48xlarge for TP-sharding tests.
* `g6e.12xlarge` — 4× L40S, 192 GB VRAM (equal total VRAM as g6.48xlarge, half
  the GPUs). ~$6.67/hr us-east-1.
* `g6.24xlarge` — 4× L4, 96 GB VRAM, ~$6.68/hr us-east-1.

None of the above was launched — they diverge from the briefing's "single
g6.48xlarge, 8-way L4 TP" measurement goal and the operator did not authorise
a substitution.

## `g6e.48xlarge` on-demand capacity search log (2026-12-10, follow-up)

Operator pivoted the Part 2 cell to `g6e.48xlarge` (8× L40S, 384 GB total
VRAM, ~$15.07/hr) after `g6.48xlarge` was globally sold out. Probed every
region where `g6e.48xlarge` is offered **and** the account has G/VT quota
headroom (768 vCPU, enough for 192 vCPU); every AZ refused.

| Region        | AZs probed                                 | Result                       |
|---------------|--------------------------------------------|------------------------------|
| `us-east-1`   | `1a`, `1b`, `1c`, `1d`                     | InsufficientInstanceCapacity |
| `us-west-2`   | `2a`, `2b`, `2c`, `2d`                     | InsufficientInstanceCapacity |
| `eu-central-1`| `1a`, `1b`, `1c`                           | InsufficientInstanceCapacity |
| `ap-south-1`  | `1a`, `1b`                                 | InsufficientInstanceCapacity |
| `us-east-2`, `ap-northeast-1` | — | G/VT quota (64 vCPU) < 192 needed            |
| `ap-southeast-2`, `ca-central-1`, `eu-west-1`, `sa-east-1` | — | `g6e.48xlarge` **not offered**  |

L40S × 8 is as sold-out as L4 × 8 right now. Both `g6.48xlarge` and
`g6e.48xlarge` on-demand are unavailable account-wide. Options for a future
attempt:

1. Reserve a `g6e.48xlarge` Capacity Reservation and wait. Reservation
   requests may still fail with `InsufficientInstanceCapacity`, but once
   held the cell can run without re-probing.
2. Fall back to 4× L40S (`g6e.12xlarge`, ~$6.67/hr, 192 GB total VRAM —
   same aggregate VRAM as the original g6.48xlarge plan). The 31B gemma4
   model at bf16 is ~62 GB of weights and would still fit comfortably with
   4-way TP; the test measures "shards cross GPU boundaries" the same way
   8-way does, with a different concurrency ceiling.
3. Retry daily — GPU on-demand capacity can free up on any weekday.

## Clean up (release capacity, stops billing)

```bash
# us-east-1 CRs
for id in cr-090e71174b7ccd8e6 cr-07ad0d8a779aa3a6c cr-07b4020fccc34c254 cr-050907d5fb684de7b; do
  aws ec2 cancel-capacity-reservation --capacity-reservation-id $id --region us-east-1
done
# ap-northeast-1 CR
aws ec2 cancel-capacity-reservation --capacity-reservation-id cr-0b9115b913c94a7c1 --region ap-northeast-1
```

## Part 2 — `g6.48xlarge` cell in sa-east-1 (completed 2026-12-11)

After the capacity hunts above exhausted all local regions, the final
wide-sweep probe (18 remaining commercial regions) landed capacity in
**`sa-east-1a`** on the FIRST shape attempt. Full probe matrix below.

### CR (created + CANCELLED after sweep)

| Instance      | CR ID                       | Region      | AZ            | Hourly   | Status       |
|---------------|-----------------------------|-------------|---------------|----------|--------------|
| `g6.48xlarge` | `cr-07f5e795b004e862c`      | sa-east-1   | sa-east-1a    | $22.69   | cancelled 2026-12-11T17:40Z (post-sweep) |

Verified Sao Paulo on-demand pricing for `g6.48xlarge` via Pricing API on
2026-12-11: **$22.6930/hr** — 70% premium over us-east-1's $13.3504 for
the same SKU.

### sa-east-1 region-local fixtures (left in place, cheap to keep)

| Resource          | Name / ID                                                 | Notes |
|-------------------|-----------------------------------------------------------|-------|
| S3 bucket         | `strands-decider-perf-bench-sa-east-1-905418241359`      | Encrypted, public-access-blocked, in sa-east-1. Cell-specific `config/` + `artifacts/` prefixes deleted; `code/` + `scripts/` left for a future sa-east-1 run. |
| Security group    | `strands-decider-perf-bench-sg` (`sg-0c94353860d916c9a`) | Default VPC `vpc-013078ca55054bfc7`, self-ingress on TCP 8000 |
| IAM role/profile  | `strands-decider-perf-bench-role` / `-profile`           | Global — reused, no change |
| Server AMI        | `ami-0a88778b2b39efd38`                                   | DL Base GPU OSS Ubuntu 22.04 (sa-east-1) |
| Client AMI        | `ami-02c39dd292bc67e69`                                   | AL2023 x86_64 (sa-east-1) |
| Default subnet    | `subnet-0adf57f77d06547f9`                                | sa-east-1a |

### `g6e.48xlarge` / `g6.48xlarge` wide-region probe matrix (CreateCapacityReservation, 2026-12-11)

| Region           | Enabled | g6e.48xlarge offered | g6.48xlarge offered | G/VT quota | Result |
|------------------|---------|----------------------|---------------------|------------|--------|
| us-west-1        | yes     | no                   | no                  | 768        | neither offered |
| **sa-east-1**    | yes     | no                   | yes                 | 768        | **g6.48xlarge/sa-east-1b: InsufficientInstanceCapacity → sa-east-1a: CAPACITY (cr-07f5e795b004e862c, active)** |
| eu-west-1        | yes     | no                   | yes                 | 768        | (not probed — sa-east-1 won first) |
| eu-west-2        | yes     | —                    | —                   | —          | (not reached — sa-east-1 won first) |
| eu-west-3        | yes     | —                    | —                   | —          | (not reached — sa-east-1 won first) |
| ap-northeast-2   | yes     | —                    | —                   | —          | (not reached) |
| ap-northeast-3   | yes     | —                    | —                   | —          | (not reached) |
| ap-southeast-1   | yes     | —                    | —                   | —          | (not reached) |
| eu-south-1/2, ap-southeast-3/4, ap-east-1, me-south-1, me-central-1, af-south-1, il-central-1 | no | — | — | — | region not opted in |

Probe stopped at first live CR per the brief. If a future hunt extends to
the remaining enabled regions, `eu-west-1` has `g6.48xlarge` offered and
768 vCPU quota headroom.

### Part 2 sweep outcome

5/5 v2 gemma4 models ran green on the single g6.48xlarge host, 0% failures
across concurrency 1..32, no OOMs. Full numbers in `results/summary.csv`
and run artifacts under `results/runs/2026-12-11/g6.48xlarge_*`. The `8x
L4-TP` accelerator row joins the cross-instance comparison plots at
`results/graphs/`. See `results/HOWTO.md` "g6.48xlarge / multi-GPU
(`--device-map auto`) addendum" for lessons-learned.
