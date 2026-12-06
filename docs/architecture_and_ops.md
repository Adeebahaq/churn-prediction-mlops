# Architecture and Runbook (B9)

## Architecture
```mermaid
flowchart LR
  Dev[Developer] -->|push/PR| GH[GitHub Actions]
  GH -->|flake8 + pytest + LLM eval| GH
  GH -->|docker push| ECR[(AWS ECR)]
  GH -->|ssh deploy| EC2

  subgraph EC2[AWS EC2 - Docker Compose]
    API[Flask + Gunicorn API]
    AF[Airflow]
    PROM[Prometheus]
    PG[Pushgateway]
    GRAF[Grafana]
  end

  Client -->|X-API-Key| API
  API -->|load model alias production| MLF[(MLflow on DagsHub)]
  API -->|non-identifying attrs + SHAP| LLM[Hosted LLM]
  AF -->|retrain / promote| MLF
  AF -->|dvc pull| DVC[(DagsHub DVC remote)]
  AF -->|high-risk list| S3[(AWS S3)]
  AF -->|drift_share| PG
  PROM -->|scrape /metrics| API
  PROM --> PG
  GRAF --> PROM
```

## Runbook
| Task | Command |
|------|---------|
| Start locally (with Ollama) | `docker compose --profile local -f docker-compose.yml -f docker-compose.monitoring.yml up --build` |
| Start on EC2 (hosted LLM) | `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d` |
| Logs of one service | `docker compose logs -f api` |
| Stop all | `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml down` |
| Pull Ollama model (local, once) | `docker compose exec ollama ollama pull llama3.1:8b` |
| Force drift -> retrain demo | Airflow UI -> `drift_dag` -> Trigger DAG w/ config `{"simulate": true}` |
| Rollback model | `python scripts/rollback.py --version <N>` (repoints alias `production`; no redeploy) |
| Rollback image | on EC2: `API_IMAGE=<ecr>/churn-api:<old-sha> docker compose ... up -d --no-build` |

## URLs
API :5000 | Airflow :8080 (admin) | Grafana :3000 (admin) | Prometheus :9090 | Pushgateway :9091

## Troubleshooting
- **API restarts / 500 on first request**: check `docker compose logs api`; usually missing `DAGSHUB_TOKEN` or no `production` alias in MLflow.
- **Grafana empty**: Prometheus -> Status -> Targets must show `churn-api` UP.
- **Airflow DAG not visible**: `docker compose logs airflow-scheduler` for import errors.
- **boto3 NoCredentials on EC2**: instance role missing, or hop limit not 2, or empty `AWS_*` in `.env`.
