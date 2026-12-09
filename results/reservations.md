# Part 1 — AWS Capacity Reservations

**AWS account:** `905418241359`
**Region:** `us-east-1`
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

| Instance        | Reservation ID              | AZ          | Count | ~$/hr | 48-h max cost |
|-----------------|-----------------------------|-------------|-------|-------|---------------|
| `c7i.2xlarge`   | `cr-090e71174b7ccd8e6`      | us-east-1a  | 1     | $0.36 | $17.28        |
| `c6g.2xlarge`   | `cr-07ad0d8a779aa3a6c`      | us-east-1a  | 1     | $0.27 | $12.96        |
| `trn1.2xlarge`  | `cr-07b4020fccc34c254`      | us-east-1f  | 1     | $1.34 | $64.32        |
| `g6.xlarge`     | `cr-050907d5fb684de7b`      | us-east-1d  | 1     | $0.80 | $38.40        |

**Total: 4 reservations, ~$2.77/hr aggregate, $132.96 max exposure over the 48-h window.**

## Not reserved

| Instance        | Status                                                                                  |
|-----------------|-----------------------------------------------------------------------------------------|
| `g6e.xlarge`    | **InsufficientInstanceCapacity across every AZ in `us-east-1` that offers it** (1a, 1b, 1c, 1d). Try `us-west-2` or retry `us-east-1` later. |

## AZ constraints that forced the spread

- `trn1.2xlarge` is only offered in `us-east-1a` and `us-east-1f`. `1a` had no capacity.
- `g6.xlarge` had capacity in `1d` only.
- `c7i.2xlarge` and `c6g.2xlarge` landed in `1a`.

This means the Part 1 campaign is spread across **three different AZs**, so any
pair-wise latency comparisons between hosts go cross-AZ. For same-host benchmarks
(the only kind the suite actually produces) this is harmless.

## Verify / inspect

```bash
aws ec2 describe-capacity-reservations \
  --region us-east-1 \
  --filters "Name=tag:Project,Values=strands-decider-perf" "Name=state,Values=active" \
  --query 'CapacityReservations[].{Id:CapacityReservationId,Type:InstanceType,AZ:AvailabilityZone,End:EndDate}' \
  --output table
```

## Clean up (release capacity, stops billing)

```bash
for id in cr-090e71174b7ccd8e6 cr-07ad0d8a779aa3a6c cr-07b4020fccc34c254 cr-050907d5fb684de7b; do
  aws ec2 cancel-capacity-reservation --capacity-reservation-id $id --region us-east-1
done
```
