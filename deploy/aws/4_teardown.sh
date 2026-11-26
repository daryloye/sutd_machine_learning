#!/usr/bin/env bash
# Stop paying: terminate the API instances and delete the security group.
# PURGE=1 also deletes the ECR repository and the artefact bucket.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env

IDS=$(aws_ ec2 describe-instances \
        --filters Name=tag:app,Values="$APP" Name=instance-state-name,Values=pending,running,stopping,stopped \
        --query 'Reservations[].Instances[].InstanceId' --output text)
if [[ -n "$IDS" ]]; then
  echo "Terminating $IDS"
  # shellcheck disable=SC2086
  aws ec2 terminate-instances --instance-ids $IDS >/dev/null
  # shellcheck disable=SC2086
  aws ec2 wait instance-terminated --instance-ids $IDS
fi

SG=$(aws_ ec2 describe-security-groups --filters Name=group-name,Values="$APP-sg" \
       --query 'SecurityGroups[0].GroupId' --output text)
[[ "$SG" != "None" && -n "$SG" ]] && aws ec2 delete-security-group --group-id "$SG" && echo "Deleted $SG"

if [[ "${PURGE:-0}" == "1" ]]; then
  ACCOUNT=$(aws_ sts get-caller-identity --query Account --output text)
  aws ecr delete-repository --repository-name "$ECR_REPO" --force >/dev/null 2>&1 && echo "Deleted ECR $ECR_REPO" || true
  BUCKET="${BUCKET:-$APP-artifacts-$ACCOUNT-$AWS_REGION}"
  echo "Bucket $BUCKET is versioned; empty it in the S3 console (Empty bucket), then delete it."
fi
echo "Done."
