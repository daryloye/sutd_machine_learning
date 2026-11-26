#!/usr/bin/env bash
# Launch one EC2 instance that pulls the image from ECR and serves the API on port 80.
# Run ./1_push_image.sh first. Prints the public URL when /health answers.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env

ACCOUNT=$(aws_ sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
IMAGE="$REGISTRY/$ECR_REPO:$TRACK"

# Latest Amazon Linux 2023 AMI (SSM parameter, with a describe-images fallback)
AMI=$(aws_ ssm get-parameter \
        --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
        --query Parameter.Value --output text 2>/dev/null) || AMI=""
if [[ -z "$AMI" || "$AMI" == "None" ]]; then
  AMI=$(aws_ ec2 describe-images --owners amazon \
          --filters "Name=name,Values=al2023-ami-2023*-x86_64" "Name=state,Values=available" \
          --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
fi

# Security group in the default VPC: HTTP from ALLOWED_CIDR, SSH only if a key is set
VPC=$(aws_ ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws_ ec2 describe-security-groups \
       --filters Name=group-name,Values="$APP-sg" Name=vpc-id,Values="$VPC" \
       --query 'SecurityGroups[0].GroupId' --output text)
if [[ "$SG" == "None" || -z "$SG" ]]; then
  SG=$(aws_ ec2 create-security-group --group-name "$APP-sg" --vpc-id "$VPC" \
         --description "$APP API" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG" \
    --protocol tcp --port 80 --cidr "$ALLOWED_CIDR" >/dev/null
  if [[ -n "$KEY_NAME" ]]; then
    aws ec2 authorize-security-group-ingress --group-id "$SG" \
      --protocol tcp --port 22 --cidr "$ALLOWED_CIDR" >/dev/null
  fi
fi

# CloudWatch log group for the container's logs, kept for 7 days
aws logs create-log-group --log-group-name "$LOG_GROUP" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 7 2>/dev/null || true

# A relative path, so the Windows AWS CLI can read it too
USER_DATA=".user_data.rendered.sh"
trap 'rm -f "$USER_DATA"' EXIT
sed -e "s|__REGION__|$AWS_REGION|g" -e "s|__REGISTRY__|$REGISTRY|g" \
    -e "s|__IMAGE__|$IMAGE|g" -e "s|__LOG_GROUP__|$LOG_GROUP|g" user_data.sh.tpl > "$USER_DATA"

KEY_ARGS=()
[[ -n "$KEY_NAME" ]] && KEY_ARGS=(--key-name "$KEY_NAME")

INSTANCE=$(aws_ ec2 run-instances \
  --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --count 1 \
  --iam-instance-profile Name="$INSTANCE_PROFILE" \
  --security-group-ids "$SG" ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
  --metadata-options HttpTokens=required \
  --user-data "file://$USER_DATA" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$APP-$TRACK},{Key=app,Value=$APP}]" \
  --query 'Instances[0].InstanceId' --output text)
echo "Launched $INSTANCE ($INSTANCE_TYPE, $AMI); waiting for it to run..."
aws ec2 wait instance-running --instance-ids "$INSTANCE"

IP=$(aws_ ec2 describe-instances --instance-ids "$INSTANCE" \
       --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "Public IP $IP. Installing Docker and pulling the image takes 2 to 4 minutes."

for _ in $(seq 1 40); do
  if curl -fsS --max-time 3 "http://$IP/health" >/dev/null 2>&1; then
    echo "API is up:  http://$IP/docs"
    echo "Health:     http://$IP/health"
    echo "Logs:       CloudWatch log group $LOG_GROUP"
    exit 0
  fi
  sleep 10
done
echo "No answer from http://$IP/health yet. Check the instance's system log:"
echo "  aws ec2 get-console-output --instance-id $INSTANCE --latest --output text | tail -40"
exit 1
