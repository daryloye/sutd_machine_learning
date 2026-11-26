#!/usr/bin/env bash
# Only for your OWN AWS account (Learner Lab cannot create roles; it already has LabInstanceProfile).
# Creates an EC2 role that may pull from ECR and write CloudWatch logs.
set -euo pipefail
NAME="${NAME:-student-support-ec2}"
aws iam create-role --role-name "$NAME" --assume-role-policy-document '{
  "Version": "2012-10-17",
  "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]
}' >/dev/null
aws iam attach-role-policy --role-name "$NAME" \
  --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam attach-role-policy --role-name "$NAME" \
  --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
aws iam create-instance-profile --instance-profile-name "$NAME" >/dev/null
aws iam add-role-to-instance-profile --instance-profile-name "$NAME" --role-name "$NAME"
echo "Created instance profile $NAME. Use: INSTANCE_PROFILE=$NAME ./2_deploy_ec2.sh"
