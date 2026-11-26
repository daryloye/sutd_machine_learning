# Deploying the API on AWS

The API image is pushed to Amazon ECR and runs on a single EC2 instance. Its logs go to CloudWatch, and the trained models and reports are kept in a private S3 bucket.

```
laptop ── docker build ──► ECR (image) ──► EC2 t3.small, Docker, port 80 ──► CloudWatch Logs
   └──── models/, reports/ ───────────────► S3 bucket (versioned, private)
```

One instance is enough here. A school scores a cohort once a year, so there is no load to scale for. Running the same image on ECS Fargate or App Runner is listed under "Other options" below.

## What you need

- Docker Desktop, running.
- AWS CLI v2 with working credentials (`aws sts get-caller-identity` should print your account).
- Trained models: run `make all` (and `make common` or `make science` for those tracks).
- A bash shell. On Windows, use **Git Bash**, which comes with Git for Windows. Set `PY=py` if `python` is not found.

### AWS Academy Learner Lab

1. Start the lab and open **AWS Details**. Copy the three credential lines into `~/.aws/credentials` under `[default]`. They expire when the session ends (about 4 hours), so copy them again each session.
2. Stay in **us-east-1**, which is the default in `config.env`.
3. Use the lab's existing instance profile, `LabInstanceProfile`, which is also the default. Learner Lab cannot create IAM roles, so skip `0_iam_own_account.sh`.
4. Instances stop when the lab session ends. When you start the lab again, the instance comes back with a **new public IP**. Look it up in the EC2 console.

### Your own AWS account

Run `./0_iam_own_account.sh` once. Then add `INSTANCE_PROFILE=student-support-ec2` before each deploy command.

## Steps

Run these from the repository root:

| Step | Command | What it does |
|---|---|---|
| 1 | `make aws-push` | Bundles the deployed model, builds the image for linux/amd64, creates the ECR repository and pushes `student-support:maths`. |
| 2 | `make aws-deploy` | Creates a security group (HTTP on port 80), launches the instance with `user_data.sh.tpl`, and waits until `/health` answers. Prints the URL. |
| 3 | `make aws-artifacts` | Copies `models/`, `reports/`, `dist/models/` and `configs/` to `s3://student-support-artifacts-<account>-<region>/runs/<time>/`. |
| 4 | `make aws-teardown` | Terminates the instance and deletes the security group. Add `PURGE=1` to delete the ECR repository too. |

Other model tracks: `make aws-push aws-deploy TRACK=common`. The `common` track uses only the questions asked in both 2022 and 2025, so it is the one that suits a 2025 cohort.

To check it works:

```bash
curl http://<public-ip>/health
curl -X POST http://<public-ip>/predict -H 'Content-Type: application/json' \
     -d '{"features": {"ESCS": -1.2, "MATHEFF": -0.5, "ANXMAT": 0.8}}'
```

Open `http://<public-ip>/docs` for the interactive page used in the live demo.

## Settings

All settings are in `config.env`. You can override any of them for one command, for example `INSTANCE_TYPE=t3.medium make aws-deploy`.

| Setting | Default | Notes |
|---|---|---|
| `AWS_REGION` | `us-east-1` | Learner Lab allows only us-east-1. |
| `TRACK` | `maths` | `maths`, `common` or `science`. |
| `INSTANCE_TYPE` | `t3.small` | 2 GB of RAM. A t3.micro may run out of memory while loading the models. |
| `INSTANCE_PROFILE` | `LabInstanceProfile` | Must be allowed to pull from ECR and write to CloudWatch Logs. |
| `ALLOWED_CIDR` | `0.0.0.0/0` | Who can call the API. Set it to `<your-ip>/32` outside the demo. |
| `KEY_NAME` | empty | An EC2 key pair for SSH. In Learner Lab it is `vockey`. |

## Monitoring

- **Latency.** Every response carries an `X-Latency-ms` header, and the request log line ends up in the CloudWatch log group `/student-support/api`.
- **Container health.** The image has a Docker `HEALTHCHECK` that calls `/health`. Docker restarts the container if it stops (`--restart unless-stopped`).
- **Drift.** Data and performance drift are checked offline by `make external` (PSI and 2025 recall). The results are uploaded with the reports in step 3.

## Cost

- **t3.small:** about USD 0.02 an hour.
- **ECR and S3:** a few cents a month at this size.
- **Lab budget:** run `make aws-teardown` after the demo so the instance does not use up the budget.

## Troubleshooting

- **`/health` does not answer after 5 minutes.** Read the boot log with `aws ec2 get-console-output --instance-id <id> --latest --output text | tail -40`. The usual causes are:
  - the instance profile is not allowed to pull from ECR;
  - the image was built for ARM (always build with `make aws-push`, which sets linux/amd64).
- **`ExpiredToken`.** Learner Lab credentials have expired. Copy them again from AWS Details.
- **No CloudWatch logs.** The instance role may not be allowed to write logs. The container still starts, but logs stay on the instance (`docker logs api` over SSH).

## Other options

- **ECS Fargate:** runs the same ECR image without managing a server. You need a task definition with port 8000 and a public IP or a load balancer, and it costs more for an always-on demo.
- **App Runner:** the simplest managed option, if your account offers it. Point it at the ECR image, port 8000. The image reads `PORT` from the environment.
