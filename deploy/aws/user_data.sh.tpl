#!/bin/bash
# Runs once, as root, when the EC2 instance first boots (Amazon Linux 2023).
set -euxo pipefail
dnf install -y docker
systemctl enable --now docker

aws ecr get-login-password --region __REGION__ \
  | docker login --username AWS --password-stdin __REGISTRY__
docker pull __IMAGE__

# Port 80 on the instance -> 8000 in the container. Logs go to CloudWatch;
# if the instance role may not write logs, fall back to local Docker logs.
docker run -d --name api --restart unless-stopped -p 80:8000 \
  --log-driver awslogs \
  --log-opt awslogs-region=__REGION__ \
  --log-opt awslogs-group=__LOG_GROUP__ \
  --log-opt awslogs-stream="$(hostname)" \
  __IMAGE__ \
|| { docker rm -f api || true
     docker run -d --name api --restart unless-stopped -p 80:8000 __IMAGE__; }
