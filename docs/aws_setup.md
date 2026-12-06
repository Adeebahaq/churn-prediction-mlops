# AWS Setup (B3)

Region used below: `ap-south-1` (Mumbai, closest to Lahore). Any region works; use the same one everywhere.

## 1. S3 bucket (nightly high-risk list)
1. Console -> S3 -> Create bucket -> name e.g. `churn-mlops-<yourname>` -> keep "Block all public access" ON.
2. Put the name in `.env` as `S3_BUCKET` (tell Izma; her batch DAG writes here).

## 2. ECR repository (Docker images)
1. Console -> ECR -> Create repository -> name `churn-api` (private).

## 3. IAM
**a) Role for the EC2 instance** (so containers can read ECR and write S3 without keys)
1. IAM -> Roles -> Create role -> AWS service -> EC2.
2. Attach `AmazonEC2ContainerRegistryReadOnly`.
3. Create inline policy: allow `s3:PutObject`, `s3:GetObject`, `s3:ListBucket` on your bucket and `bucket/*`.
4. Name it `churn-ec2-role`.

**b) User for GitHub Actions**
1. IAM -> Users -> Create user `github-actions` -> attach `AmazonEC2ContainerRegistryPowerUser`.
2. Security credentials -> Create access key -> "Application running outside AWS". Save both values.

## 4. EC2 instance
1. Launch instance: Ubuntu 22.04, **t3.large** (8 GB RAM; Airflow + Grafana + Prometheus do not fit in 1-2 GB). If budget is tight use t3.medium + 4 GB swap.
2. Storage: 30 GB. IAM instance profile: `churn-ec2-role`.
3. Advanced -> Metadata -> "Metadata response hop limit" = **2** (lets containers use the role).
4. Create a key pair `.pem` (this is your SSH key).
5. Security group inbound rules:

| Port | Source | Why |
|------|--------|-----|
| 22 | My IP | SSH |
| 5000 | Anywhere (or My IP) | API |
| 3000 | My IP | Grafana |
| 8080 | My IP | Airflow |
| 9090 | My IP | Prometheus |

## 5. Prepare the server (SSH in once)
```bash
ssh -i key.pem ubuntu@<EC2_PUBLIC_IP>
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git awscli
sudo usermod -aG docker ubuntu && exit        # log in again so group applies
ssh -i key.pem ubuntu@<EC2_PUBLIC_IP>
git clone https://github.com/<you>/<repo>.git churn-prediction-mlops
cd churn-prediction-mlops
cp .env.example .env && nano .env            # fill secrets; DELETE the AWS_* lines; LLM_PROVIDER=hosted
mkdir -p data/feedback
```
If the repo is private, clone with a GitHub personal access token (`https://<token>@github.com/...`).

## 6. GitHub Secrets
Repo -> Settings -> Secrets and variables -> Actions -> New repository secret:

| Secret | Value |
|--------|-------|
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | from step 3b |
| `AWS_REGION` | `ap-south-1` |
| `EC2_HOST` | EC2 public IP |
| `EC2_USER` | `ubuntu` |
| `EC2_SSH_KEY` | full contents of the `.pem` file |

## 7. First deploy and check
Push to `main` -> Actions tab should go green -> then
```bash
curl http://<EC2_IP>:5000/health
```
Grafana: `http://<EC2_IP>:3000`, Airflow: `http://<EC2_IP>:8080`.

## 8. Cost warning
Stop the instance when not demoing (EC2 console -> Stop). Elastic IP is optional; without it the public IP changes after a stop, so update `EC2_HOST`.
