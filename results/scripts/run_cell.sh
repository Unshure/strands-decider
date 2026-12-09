#!/usr/bin/env bash
# run_cell.sh — end-to-end benchmark one (model, instance_type) cell.
#
# Spins up a GPU/compute "server" host (into a Capacity Reservation when given)
# and a separate same-AZ "client" host, runs smoke + standard benchmarks via the
# strands-decider benchmark runner, pulls the artifact set back to the local
# `results/runs/<date>/...` tree, appends a row to `results/summary.csv`, and
# tears both EC2 instances down.
#
# Usage:
#   run_cell.sh <instance_type> <availability_zone> <capacity_reservation_id|none> <model_id> <region>
#
# Example:
#   run_cell.sh g6.xlarge us-east-1d cr-050907d5fb684de7b \
#     StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 us-east-1
#
# Preconditions (idempotent — the first canary already created these):
#   * IAM role/profile `strands-decider-perf-bench-role` / `-profile`
#     with AmazonSSMManagedInstanceCore + AmazonS3FullAccess.
#   * Security group `strands-decider-perf-bench-sg` in each target region's
#     default VPC with self-ingress on TCP 8000.
#   * S3 bucket `strands-decider-perf-bench-<account>` (regional; create one
#     per region if running outside us-east-1).
#   * A fresh source tarball at s3://.../code/strands-decider-HEAD.tar.gz
#     (regenerate before each campaign: `git archive --format=tar HEAD | gzip`).
#   * `ada credentials update --account 905418241359 --role Admin --once`.
#
# What this script does NOT do:
#   * Cancel the Capacity Reservation (the operator keeps the pool held).
#   * Mutate the IAM role/profile, SG, or S3 bucket (reused across cells).
#   * Push to git — commit the produced artifacts yourself.
#
# Design notes:
#   * The client is on-demand (c7i.xlarge in us-east-1, c6i.xlarge elsewhere);
#     no CR is used for it. It must land in the same AZ as the server so the
#     measured latency is intra-AZ.
#   * The server runs `strands-decider serve --host 0.0.0.0 --port 8000`.
#   * The client runs `PYTHONPATH=src uv run --project benchmark python -m
#     benchmark.runner run <env> <model>` first with `--smoke`, then standard.
#   * All AWS resources are tagged `Project=strands-decider-perf, Owner=ncclegg`.

set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "usage: $0 <instance_type> <availability_zone> <capacity_reservation_id|none> <model_id> <region>" >&2
  exit 2
fi

INSTANCE_TYPE="$1"
AZ="$2"
CR_ID="$3"
MODEL_ID="$4"
REGION="$5"

ACCOUNT="${AWS_ACCOUNT:-905418241359}"
BUCKET="strands-decider-perf-bench-${ACCOUNT}"
ROLE="strands-decider-perf-bench-role"
PROFILE="strands-decider-perf-bench-profile"
SG_NAME="strands-decider-perf-bench-sg"
CLIENT_TYPE="${CLIENT_INSTANCE_TYPE:-c7i.xlarge}"
# Ubuntu Deep Learning Base GPU OSS NVIDIA driver AMI (resolved per region).
# Switch the parameter name if you ever want the AL2023 variant.
SERVER_AMI_PARAM="/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
CLIENT_AMI_PARAM="/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-6.1-x86_64"
MODEL_SLUG="$(echo "$MODEL_ID" | tr '/' '-')"
DATE="$(date -u +%Y-%m-%d)"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_LABEL="${INSTANCE_TYPE}_${MODEL_SLUG}_${TIMESTAMP}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_DIR_LOCAL="${REPO_ROOT}/results/runs/${DATE}/${RUN_LABEL}"

msg() { printf '\n==> %s\n' "$*"; }

# ---------- discover network ----------
SUBNET_ID="$(aws ec2 describe-subnets --region "$REGION" \
  --filters "Name=defaultForAz,Values=true" "Name=availability-zone,Values=$AZ" \
  --query 'Subnets[0].SubnetId' --output text)"
if [ -z "$SUBNET_ID" ] || [ "$SUBNET_ID" = "None" ]; then
  echo "no default subnet in $AZ" >&2; exit 1
fi
VPC_ID="$(aws ec2 describe-subnets --region "$REGION" --subnet-ids "$SUBNET_ID" \
  --query 'Subnets[0].VpcId' --output text)"
SG_ID="$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)"
if [ "$SG_ID" = "None" ] || [ -z "$SG_ID" ]; then
  msg "creating SG in $VPC_ID"
  SG_ID="$(aws ec2 create-security-group --region "$REGION" \
    --group-name "$SG_NAME" --vpc-id "$VPC_ID" \
    --description 'strands-decider perf benchmark server+client intra-SG' \
    --tag-specifications 'ResourceType=security-group,Tags=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg}]' \
    --query 'GroupId' --output text)"
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=8000,ToPort=8000,UserIdGroupPairs=[{GroupId=$SG_ID}]" >/dev/null
fi

SERVER_AMI="$(aws ssm get-parameter --region "$REGION" --name "$SERVER_AMI_PARAM" \
  --query 'Parameter.Value' --output text)"
CLIENT_AMI="$(aws ssm get-parameter --region "$REGION" --name "$CLIENT_AMI_PARAM" \
  --query 'Parameter.Value' --output text)"

# ---------- CR spec ----------
CR_SPEC="CapacityReservationPreference=open"
if [ "$CR_ID" != "none" ] && [ -n "$CR_ID" ]; then
  CR_SPEC="CapacityReservationTarget={CapacityReservationId=$CR_ID}"
fi

# ---------- launch ----------
msg "launching server ($INSTANCE_TYPE) + client ($CLIENT_TYPE) in $AZ"
SERVER_ID="$(aws ec2 run-instances --region "$REGION" \
  --image-id "$SERVER_AMI" --instance-type "$INSTANCE_TYPE" \
  --subnet-id "$SUBNET_ID" --security-group-ids "$SG_ID" \
  --iam-instance-profile "Name=$PROFILE" \
  --capacity-reservation-specification "$CR_SPEC" \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg},{Key=Name,Value=sd-bench-server-$INSTANCE_TYPE},{Key=Role,Value=server}]" \
  --query 'Instances[0].InstanceId' --output text)"
CLIENT_ID="$(aws ec2 run-instances --region "$REGION" \
  --image-id "$CLIENT_AMI" --instance-type "$CLIENT_TYPE" \
  --subnet-id "$SUBNET_ID" --security-group-ids "$SG_ID" \
  --iam-instance-profile "Name=$PROFILE" \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=50,VolumeType=gp3,DeleteOnTermination=true}' \
  --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=strands-decider-perf},{Key=Owner,Value=ncclegg},{Key=Name,Value=sd-bench-client-$CLIENT_TYPE},{Key=Role,Value=client}]" \
  --query 'Instances[0].InstanceId' --output text)"
echo "server=$SERVER_ID client=$CLIENT_ID"

cleanup() {
  msg "cleanup: terminating $SERVER_ID $CLIENT_ID"
  aws ec2 terminate-instances --region "$REGION" --instance-ids "$SERVER_ID" "$CLIENT_ID" >/dev/null || true
}
trap cleanup EXIT

aws ec2 wait instance-running --region "$REGION" --instance-ids "$SERVER_ID" "$CLIENT_ID"
# Wait for SSM online on both
for _ in $(seq 1 30); do
  ready=$(aws ssm describe-instance-information --region "$REGION" \
    --filters "Key=InstanceIds,Values=$SERVER_ID,$CLIENT_ID" \
    --query 'length(InstanceInformationList[?PingStatus==`Online`])' --output text)
  [ "$ready" = "2" ] && break
  sleep 10
done
SERVER_IP="$(aws ec2 describe-instances --region "$REGION" --instance-ids "$SERVER_ID" \
  --query 'Reservations[0].Instances[0].PrivateIpAddress' --output text)"
echo "server private IP: $SERVER_IP"

# ---------- bootstrap server ----------
msg "bootstrapping server (uv sync --extra cuda --extra benchmark, causal-conv1d, serve)"
SERVER_CMD=$(aws ssm send-command --region "$REGION" \
  --instance-ids "$SERVER_ID" \
  --document-name "AWS-RunShellScript" \
  --timeout-seconds 3600 \
  --parameters "commands=[\"aws s3 cp s3://$BUCKET/scripts/server-bootstrap.sh /tmp/b.sh && bash /tmp/b.sh $MODEL_ID\"],executionTimeout=[\"3600\"]" \
  --query 'Command.CommandId' --output text)

# ---------- bootstrap client ----------
msg "bootstrapping client (uv sync for benchmark subproject)"
CLIENT_CMD=$(aws ssm send-command --region "$REGION" \
  --instance-ids "$CLIENT_ID" \
  --document-name "AWS-RunShellScript" \
  --timeout-seconds 1800 \
  --parameters "commands=[\"aws s3 cp s3://$BUCKET/scripts/client-bootstrap.sh /tmp/b.sh && bash /tmp/b.sh\"],executionTimeout=[\"1800\"]" \
  --query 'Command.CommandId' --output text)

wait_cmd() {
  local cmd="$1" inst="$2" label="$3"
  for _ in $(seq 1 240); do
    s=$(aws ssm get-command-invocation --region "$REGION" --command-id "$cmd" --instance-id "$inst" --query Status --output text 2>/dev/null || true)
    case "$s" in Success) echo "$label OK"; return 0;;
      Failed|TimedOut|Cancelled) echo "$label $s"; return 1;;
    esac
    sleep 15
  done
  echo "$label timeout"; return 1
}
wait_cmd "$CLIENT_CMD" "$CLIENT_ID" client
wait_cmd "$SERVER_CMD" "$SERVER_ID" server

# ---------- wait for server /health ----------
msg "waiting for http://$SERVER_IP:8000/health from client"
HEALTH_CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$CLIENT_ID" \
  --document-name AWS-RunShellScript --timeout-seconds 1800 \
  --parameters "commands=[\"for i in \$(seq 1 120); do if curl -fsS http://$SERVER_IP:8000/health >/dev/null; then echo READY; exit 0; fi; sleep 10; done; echo NOT_READY; exit 1\"],executionTimeout=[\"1800\"]" \
  --query 'Command.CommandId' --output text)
wait_cmd "$HEALTH_CMD" "$CLIENT_ID" health

# ---------- write environment.yaml on client ----------
msg "installing environment.yaml on client"
PRICING_HOURLY="${PRICING_HOURLY:-null}"
ENV_NAME="${INSTANCE_TYPE}-${AZ}"
# Env file on the client at benchmark/environments/<env>/environment.yaml
ENV_YAML="name: $ENV_NAME
models:
  - $MODEL_ID
endpoint: http://$SERVER_IP:8000
timeout_s: 300
lifecycle:
  type: external
pricing:
  hourly_usd: $PRICING_HOURLY
"
# Put through S3 to avoid shell quoting
printf '%s' "$ENV_YAML" > /tmp/env.yaml
aws s3 cp /tmp/env.yaml "s3://$BUCKET/config/environment-$ENV_NAME.yaml" >/dev/null
INSTALL_CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$CLIENT_ID" \
  --document-name AWS-RunShellScript --timeout-seconds 300 \
  --parameters "commands=[\"sudo -u ec2-user mkdir -p /home/ec2-user/strands-decider/benchmark/environments/$ENV_NAME/runs && sudo -u ec2-user aws s3 cp s3://$BUCKET/config/environment-$ENV_NAME.yaml /home/ec2-user/strands-decider/benchmark/environments/$ENV_NAME/environment.yaml\"],executionTimeout=[\"300\"]" \
  --query 'Command.CommandId' --output text)
wait_cmd "$INSTALL_CMD" "$CLIENT_ID" install_env

# ---------- run smoke ----------
msg "smoke run"
SMOKE_CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$CLIENT_ID" \
  --document-name AWS-RunShellScript --timeout-seconds 1800 \
  --parameters "commands=[\"sudo -u ec2-user -H bash -lc 'cd /home/ec2-user/strands-decider && PYTHONPATH=src /home/ec2-user/.local/bin/uv run --project benchmark python -m benchmark.runner run $ENV_NAME $MODEL_ID --smoke'\"],executionTimeout=[\"1800\"]" \
  --query 'Command.CommandId' --output text)
wait_cmd "$SMOKE_CMD" "$CLIENT_ID" smoke

# ---------- run standard ----------
msg "standard run"
STD_CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$CLIENT_ID" \
  --document-name AWS-RunShellScript --timeout-seconds 3600 \
  --parameters "commands=[\"sudo -u ec2-user -H bash -lc 'cd /home/ec2-user/strands-decider && PYTHONPATH=src /home/ec2-user/.local/bin/uv run --project benchmark python -m benchmark.runner run $ENV_NAME $MODEL_ID'\"],executionTimeout=[\"3600\"]" \
  --query 'Command.CommandId' --output text)
wait_cmd "$STD_CMD" "$CLIENT_ID" standard

# ---------- collect artifacts ----------
msg "tarring artifacts and uploading to S3"
TAR_CMD=$(aws ssm send-command --region "$REGION" --instance-ids "$CLIENT_ID" \
  --document-name AWS-RunShellScript --timeout-seconds 300 \
  --parameters "commands=[\"cd /home/ec2-user/strands-decider/benchmark/environments/$ENV_NAME && tar -czf /tmp/artifacts.tgz runs && aws s3 cp /tmp/artifacts.tgz s3://$BUCKET/artifacts/$RUN_LABEL.tgz\"],executionTimeout=[\"300\"]" \
  --query 'Command.CommandId' --output text)
wait_cmd "$TAR_CMD" "$CLIENT_ID" collect

mkdir -p "$RUN_DIR_LOCAL"
aws s3 cp "s3://$BUCKET/artifacts/$RUN_LABEL.tgz" /tmp/artifacts.tgz >/dev/null
tar -xzf /tmp/artifacts.tgz -C "$RUN_DIR_LOCAL" --strip-components=1
echo "artifacts in $RUN_DIR_LOCAL"

# cleanup implicit via trap
