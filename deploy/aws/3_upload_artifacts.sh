#!/usr/bin/env bash
# Copy the trained models, reports and the bundled serving models to a private,
# versioned S3 bucket, under a dated run folder. This is the project's artefact store.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env
cd ../..

ACCOUNT=$(aws_ sts get-caller-identity --query Account --output text)
BUCKET="${BUCKET:-$APP-artifacts-$ACCOUNT-$AWS_REGION}"
RUN="${RUN:-$(date -u +%Y%m%dT%H%M%SZ)}"

if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  echo "Creating bucket $BUCKET"
  if [[ "$AWS_REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$BUCKET" \
      --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null
  fi
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
fi

for d in models reports dist/models configs; do
  [[ -d "$d" ]] && aws s3 sync "$d" "s3://$BUCKET/runs/$RUN/$d" --exclude ".gitkeep" --only-show-errors
done
echo "Uploaded to s3://$BUCKET/runs/$RUN/"
