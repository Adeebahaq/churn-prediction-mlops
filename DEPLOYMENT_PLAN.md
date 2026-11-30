# Deliverable 2 – Deployment Plan & Work Split

Project: End-to-End MLOps Pipeline for Telecom Customer Churn Prediction

Deliverable 1 is done: DVC pipeline (ingest → validate → preprocess → train_baseline → train_main → evaluate), MLflow tracking and registry on DagsHub, `telco_churn_classifier` v1 registered.

Deliverable 2 deploys the whole system. The work is split between two people so the **total effort is equal** (20 points each) and **each person gets a mix of hard, medium and easy tasks**. Points: Easy = 1, Medium = 2, Hard = 3.

| Track | Theme | Owner | Points |
|-------|-------|-------|--------|
| **A** | API, LLM and model lifecycle | Izma Asif | 20 |
| **B** | Platform, deployment and monitoring | _Person B_ | 20 |

---

## 1. Decisions Made

| Topic | Decision |
|-------|----------|
| DVC remote | **Stay on DagsHub.** No migration to S3. S3 is used only for the nightly high-risk batch output. |
| LLM in the **deployed** demo | **Hosted-API LLM** (provider chosen via env var). Ollama is **not** run on EC2. |
| LLM in **local** runs | **Ollama** via a `local` Docker Compose profile. |
| LLM failure | Always fall back to the template-based explanation. |
| Team split | **2 people**, equal effort (see Section 2). |

---

## 2. Work Split

### Track A – API, LLM and Model Lifecycle

| # | Task | Level | Pts | Output |
|---|------|-------|-----|--------|
| A1 | Flask + Gunicorn API: `/health`, `/predict`, `/predict/batch` | Medium | 2 | `app/` |
| A2 | Load model from MLflow Registry using alias `production` (fallback `staging`) | Easy | 1 | `app/model_loader.py` |
| A3 | SHAP top-k feature attributions per prediction | Medium | 2 | `app/explain/shap_utils.py` |
| A4 | LLM explanation module: provider switch (`ollama` / `hosted`), cache, timeout, input sanitising, template fallback, versioned prompt | **Hard** | 3 | `app/explain/llm.py`, `prompts/v1.txt` |
| A5 | `/metrics` endpoint with the Prometheus metrics in Section 3.2 | Easy | 1 | `app/metrics.py` |
| A6 | `/feedback` endpoint + merging feedback data into the retraining data | Medium | 2 | `app/feedback.py` |
| A7 | LLM evaluation harness: fixed test set, checks (only supplied features cited, direction matches SHAP sign, schema valid) | Medium | 2 | `tests/llm_eval/` |
| A8 | Nightly batch scoring DAG, writes high-risk list to S3 | Medium | 2 | `airflow/dags/batch_score_dag.py` |
| A9 | Rollback script: repoint the `production` alias to a previous version | Easy | 1 | `scripts/rollback.py` |
| A10 | Retraining DAG: `dvc repro`, evaluate, **promote only if better than current production** | **Hard** | 3 | `airflow/dags/retrain_dag.py` |
| A11 | Docs: API usage, LLM design and evaluation sections of the report | Easy | 1 | `docs/` |
| | **Total** | | **20** | |

### Track B – Platform, Deployment and Monitoring

| # | Task | Level | Pts | Output |
|---|------|-------|-----|--------|
| B1 | Dockerfile for the API + `docker-compose.yml` (`api`; `ollama` under `local` profile) | Medium | 2 | `docker/`, `docker-compose.yml` |
| B2 | GitHub Actions CI/CD: flake8 → pytest → LLM eval → build image → push to ECR → deploy to EC2 | **Hard** | 3 | `.github/workflows/ci-cd.yml` |
| B3 | AWS setup: ECR, EC2, IAM roles, security groups, S3 bucket; deploy the stack to EC2 | **Hard** | 3 | `docs/aws_setup.md` |
| B4 | Airflow running in Docker (base setup that A's DAGs plug into) | Medium | 2 | `docker-compose.monitoring.yml`, `airflow/` |
| B5 | Evidently drift detection (reference vs current data), HTML + JSON report | Medium | 2 | `monitoring/drift/` |
| B6 | Drift DAG: triggers A's retraining DAG when drift is detected | Easy | 1 | `airflow/dags/drift_dag.py` |
| B7 | Prometheus config + Grafana dashboards (latency, request count, errors, LLM latency, fallback rate, drift score) | Medium | 2 | `monitoring/prometheus/`, `monitoring/grafana/` |
| B8 | Secrets and config: DagsHub token in Airflow/CI, GitHub Secrets, `.env.example` | Easy | 1 | `.env.example` |
| B9 | Docs: architecture diagram, runbook, deployment and monitoring sections of the report | Easy | 1 | `docs/` |
| B10 | API key authentication, input validation, privacy-safe logging | Easy | 1 | `app/security.py` |
| B11 | API unit and integration tests (pytest), written against the API contract | Medium | 2 | `tests/api/` |
| | **Total** | | **20** | |

Balance check: both have 20 points, 2 Hard tasks (A: A4, A10; B: B2, B3), 5 Medium tasks, and 1 docs task each.

**Dependencies to watch:** A8 and A10 need Airflow from B4, so B4 is done in Week 1. B11 and B2 need A's API, so B writes tests against the contract in Section 3.2 and runs them once A1 is merged.

---

## 3. Fixed Rules (already decided, no discussion needed)

These rules are the connection points between the two tracks. They are fixed here so each person can start immediately and the parts fit together at the end.

### 3.1 Model registry
- Registered model name: `telco_churn_classifier` (DagsHub MLflow server).
- The API loads the version with alias **`production`**. If none exists, it loads `staging`.
- Only two things change the alias: the retraining DAG (A10) and the rollback script (A9).
- MLflow stages are deprecated, so use **aliases**. A sets `production` on v1 once, as part of A2.

### 3.2 API contract (A builds it, B tests and deploys it)

`POST /predict`  (header: `X-API-Key`)

```json
// request
{ "customer": { "tenure": 12, "MonthlyCharges": 70.35, "Contract": "Month-to-month", "...": "..." } }

// response
{
  "churn_probability": 0.74,
  "risk_category": "high",
  "model_version": "1",
  "top_features": [ { "feature": "Contract", "shap": 0.21 }, { "feature": "tenure", "shap": -0.08 } ],
  "explanation": "…",
  "recommended_action": "…",
  "explanation_source": "llm"
}
```

- `explanation_source` is `llm`, `cache` or `template`.
- `POST /feedback` takes `{ "customer_id": "...", "actual_churn": 0/1 }` and appends to `data/feedback/feedback.csv`.
- Prometheus metrics at `/metrics` (A exposes, B visualises): `api_requests_total`, `api_request_latency_seconds`, `api_errors_total`, `llm_latency_seconds`, `llm_fallback_total`, `prediction_risk_total{category=…}`
- Authentication: B writes a decorator `require_api_key` in `app/security.py`. A just adds `@require_api_key` to each endpoint.

### 3.3 Who owns which files

Each file has exactly one owner, so you never edit the same file and Git conflicts are avoided. If you need a change in the other person's file, ask them or open a small PR.

| Person A owns | Person B owns |
|---------------|---------------|
| `app/` (all files except `security.py`) | `app/security.py` |
| `prompts/` | `docker/`, `docker-compose.yml`, `docker-compose.monitoring.yml` |
| `airflow/dags/batch_score_dag.py`, `airflow/dags/retrain_dag.py` | rest of `airflow/` (setup, `drift_dag.py`, requirements) |
| `scripts/rollback.py` | `.github/workflows/` |
| `tests/llm_eval/` | `tests/api/`, `monitoring/` |
| `docs/api_and_llm.md` | `docs/architecture_and_ops.md`, `docs/aws_setup.md` |

Shared files (`README.md`, `requirements.txt`, `.env.example`): each person only **adds their own lines**, in a small separate PR.

### 3.4 Run commands
- Local (with Ollama): `docker compose --profile local -f docker-compose.yml -f docker-compose.monitoring.yml up`
- Deployed (hosted LLM): `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d`

### 3.5 Secrets and privacy
- All secrets go in `.env` (git-ignored). Variables: `DAGSHUB_USER`, `DAGSHUB_TOKEN`, `MLFLOW_TRACKING_URI`, `API_KEY`, `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `AWS_*`.
- **Hosted LLM privacy rule:** send only non-identifying attributes and SHAP values. Never send customer IDs or other personal data.

---

## 4. Repo Layout

```
churn-prediction-mlops/
├── app/                      # A  (security.py is B)
├── prompts/                  # A
├── airflow/dags/             # A: batch_score_dag.py, retrain_dag.py | B: drift_dag.py
├── scripts/rollback.py       # A
├── tests/llm_eval/           # A
├── tests/api/                # B
├── docker/                   # B
├── .github/workflows/        # B
├── monitoring/               # B
├── docs/                     # A and B (separate files)
├── src/  data/  models/  reports/   # Deliverable 1 (existing)
├── docker-compose.yml                  # B
├── docker-compose.monitoring.yml       # B
└── DEPLOYMENT_PLAN.md
```

---

## 5. Git Workflow

- `main` is protected: merge only through a Pull Request, reviewed by the **other** person.
- Branch names: `<yourname>/<task>`, e.g. `izma/llm-module` (Person A), `<partner-name>/ci-cd` (Person B).
- Stay inside your own files. Changes to shared files (`README.md`, `requirements.txt`) go in a small, separate PR.
- Pull `main` before starting work each day.

---

## 6. Timeline (4 weeks)

| Week | Track A | Track B | Sync point |
|------|---------|---------|-----------|
| **1** | A1, A2 (API running locally with model from registry) | B1, B4, B8 (Docker, Airflow up, secrets) | Section 3 is fixed; A sets `production` alias on v1 |
| **2** | A3, A4, A5 (SHAP, LLM + fallback, metrics) | B10, B11, B5 (security, API tests, drift reports) | A shares a real `/predict` response |
| **3** | A10, A8, A6 (retrain DAG, batch DAG, feedback) | B2, B3, B6, B7 (CI/CD, AWS deploy, drift DAG, Grafana) | B points Prometheus at the deployed API |
| **4** | A7, A9, A11 (LLM eval, rollback, docs) | B9 + bug fixing, security check | Joint end-to-end demo and report |

---

## 7. Definition of Done (end-to-end demo checklist)

- [ ] Local: `docker compose --profile local ... up` runs API, Ollama, Airflow, Prometheus and Grafana
- [ ] Deployed: the same stack runs on EC2 using the hosted LLM (no Ollama)
- [ ] `/predict` returns probability, risk, top SHAP features and an explanation
- [ ] LLM unreachable → response still returns with `explanation_source: "template"`
- [ ] Push to `main` → CI runs lint + tests + LLM eval → image pushed to ECR → EC2 updated
- [ ] Retraining DAG promotes a new model only when F1/ROC-AUC beat the current `production`
- [ ] Nightly batch DAG writes the high-risk list to S3
- [ ] Evidently drift report is generated; simulated drift triggers retraining
- [ ] Grafana shows latency, request count, errors, LLM fallback rate
- [ ] Rollback restores the previous model version without redeploying the API
- [ ] Requests without a valid API key get `401`; no personal data in logs or LLM prompts; no secrets in Git
