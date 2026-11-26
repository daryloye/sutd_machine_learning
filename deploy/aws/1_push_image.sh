#!/usr/bin/env bash
# Build the serve image for one model track and push it to Amazon ECR.
# Needs: Docker, the AWS CLI with working credentials, trained models (make all).
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env
cd ../..

ACCOUNT=$(aws_ sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
IMAGE="$REGISTRY/$ECR_REPO:$TRACK"

if ! aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1; then
  echo "Creating ECR repository $ECR_REPO"
  aws ecr create-repository --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true >/dev/null
fi

aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"

"$PY" -m src.serve.bundle
# linux/amd64 because t3 instances are x86; this also makes Apple Silicon builds run on EC2
docker build --platform linux/amd64 --build-arg MODEL_TRACK="$TRACK" -t "$IMAGE" .
docker push "$IMAGE"
echo "Pushed $IMAGE"
