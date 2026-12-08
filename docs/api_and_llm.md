# API, LLM and Model Lifecycle

Owner: Izma Asif (Track A). This document covers the prediction API, explainability, the LLM explanation module and its evaluation, and the model lifecycle (feedback, retraining, rollback, batch scoring).

## 1. Overview

```
client -> Flask API (Gunicorn)
            |-- model loader   (MLflow registry, alias "production")
            |-- SHAP           (top 5 features per prediction)
            |-- LLM explainer  (Gemini, cache, timeout, template fallback)
            |-- /metrics       (Prometheus)
            `-- /feedback      (labels for retraining)

Airflow: retrain_dag (feedback + dvc repro + promote), batch_score_dag (nightly high-risk list)
Scripts: scripts/rollback.py (move the production alias back)
```

Run the API locally (needs the DagsHub credentials in `.env` and `dvc pull` for `data/processed/`):

```bash
flask --app app.main run --port 5000
```

## 2. API usage

All endpoints except `/health` and `/metrics` require the header `X-API-Key: <key>`. A missing or wrong key returns `401`. The check is the `require_api_key` decorator in `app/security.py`.

| Method and path | Auth | Purpose |
|---|---|---|
| `GET /health` | no | Model status and version |
| `POST /predict` | yes | One customer: probability, risk, SHAP features, explanation |
| `POST /predict/batch` | yes | Up to 1000 customers: probability and risk only |
| `POST /feedback` | yes | Store the real outcome of a customer |
| `POST /admin/reload` | yes | Reload the production model without restarting |
| `GET /metrics` | no | Prometheus metrics |

### GET /health

```json
{"model_loaded": true, "model_version": "1", "status": "ok"}
```

`status` is `degraded` and `model_loaded` is `false` when the model could not be loaded. The API retries loading on the next request.

### POST /predict

Request: a `customer` object with the 19 feature fields of the Telco dataset (`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`). `TotalCharges` is optional. When it is missing or blank, it is estimated as `tenure * MonthlyCharges`.

```bash
curl -X POST localhost:5000/predict \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"customer":{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":85.5,"TotalCharges":171}}'
```

Response (real output from model version 1):

```json
{
  "churn_probability": 0.8116,
  "risk_category": "high",
  "model_version": "1",
  "top_features": [
    {"feature": "tenure", "shap": 1.2916},
    {"feature": "InternetService", "shap": 0.7294},
    {"feature": "MonthlyCharges", "shap": -0.498},
    {"feature": "Contract", "shap": 0.45},
    {"feature": "TotalCharges", "shap": -0.3862}
  ],
  "explanation": "This customer has a high chance of leaving. ...",
  "recommended_action": "Reach out to discuss transitioning from a month-to-month contract to a longer-term plan.",
  "explanation_source": "llm"
}
```

- `risk_category` is `high` at probability 0.7 or more, `medium` at 0.4 or more, otherwise `low`. The thresholds are set with `RISK_HIGH` and `RISK_MEDIUM`.
- `explanation_source` is `llm` (fresh answer from the LLM), `cache` (answered from the cache, no LLM call) or `template` (the LLM failed or is switched off).

### POST /predict/batch

Request `{"customers": [{...}, {...}]}` with 1 to 1000 customers. The response holds `model_version` and a `predictions` list with `index`, `churn_probability` and `risk_category` for each customer. Batch calls do not compute SHAP or LLM explanations.

### POST /feedback

```bash
curl -X POST localhost:5000/feedback -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"customer_id":"7590-VHVEG","actual_churn":1}'
```

Stores the outcome in `data/feedback/feedback.csv` with the columns `customer_id`, `actual_churn` and `received_at` (UTC). See section 8.

### POST /admin/reload

Loads the current `production` model and swaps it in. The new model is loaded first, so if loading fails the API keeps serving the old model and answers `503`. Success: `{"status": "reloaded", "model_version": "1"}`.

### Error codes

| Code | When |
|---|---|
| 400 | Invalid body, missing fields (the message names them), `actual_churn` not 0 or 1, bad `customer_id`, more than 1000 customers |
| 401 | Missing or invalid `X-API-Key` |
| 500 | `/feedback` could not write the file |
| 503 | The model is not available |

A failure in SHAP or the LLM never produces an error response. SHAP falls back to an empty `top_features` list and the LLM falls back to the template explanation.

## 3. Model loading and rollback

- The registered model is `telco_churn_classifier` on the DagsHub MLflow server.
- The API loads the version with the alias `production`. If the alias does not exist, it loads `staging`. The log line `Loaded telco_churn_classifier v1 via alias 'production'` confirms which version is serving.
- The preprocessor is taken from the MLflow run when it is stored there. Otherwise it is read from `data/processed/preprocessor.joblib` (created by `dvc pull`). At the moment the training code does not store it in MLflow, so the local file is used.
- Only two things change the alias: the retraining DAG (section 9) and the rollback script.

### Rollback (A9)

```bash
python3 scripts/rollback.py --dry-run                 # show what would happen
python3 scripts/rollback.py --to 1 --yes \
  --reload-url http://localhost:5000/admin/reload      # move the alias and reload the API
```

Without `--to`, the script goes to the highest version below the current one. It checks that the target version exists and that the alias really moved. In the test run, moving production from version 5 back to version 1 and reloading the running API took 17 seconds, with no restart and no redeploy. If the reload call fails, the alias has still moved, and the API picks it up after a restart or another reload.

## 4. Explainability (SHAP)

- The explainer is chosen by model type: `LinearExplainer` for Logistic Regression and `TreeExplainer` for tree models. It is built once per model version, using `data/processed/X_train.npy` as the background data.
- `top_features` holds the 5 features with the largest absolute SHAP value, with the value rounded to 4 decimals. For the Logistic Regression model the values are in log-odds. A positive value raises the churn risk and a negative value lowers it.
- Correlated features can have opposite signs. In the example, `MonthlyCharges` and `TotalCharges` are strongly correlated, so their effects partly cancel out. The LLM is told to explain only the sign of each value and not to invent a reason for it.
- If SHAP fails for any reason, `top_features` is an empty list and the prediction is still returned.

## 5. LLM explanation module (A4)

### Flow

1. The prediction gives a risk category, a probability and the SHAP features.
2. The module builds a list of facts: for each top feature the name, the customer's value and whether it `raises` or `lowers` the risk (taken from the SHAP sign).
3. The facts go into the versioned prompt `prompts/v1.txt`. The model must answer with JSON that holds `explanation` and `recommended_action`.
4. The answer is parsed and checked. If it is invalid, the template is used.
5. The result is stored in an in-memory cache, so an identical request is answered without a second LLM call.

### Safety rules

- **Privacy:** only non-identifying attributes, the risk category and the probability are sent. Customer IDs and other personal data are never part of a prompt, and they are not logged.
- **Input handling:** customer values are cleaned before they are placed in the prompt, so free text in a field cannot change the instructions.
- **Timeout:** the call stops after `LLM_TIMEOUT` seconds (default 8).
- **Fallback:** on any failure (timeout, HTTP error such as 429 or 503, invalid answer) the API returns a template explanation built from the SHAP features, with `explanation_source: "template"`. The response still has the normal shape. This was tested with a wrong API key.
- **Prompt rules:** the prompt tells the model to use only the supplied features and values, to follow the given direction (raises or lowers), and not to invent numbers or reasons.

### Configuration

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `hosted` calls the LLM; `template` switches the LLM off (used in CI and tests) |
| `LLM_API_KEY` | Key for the hosted provider (never committed, stored in `.env`) |
| `LLM_MODEL` | Model name, currently `gemini-3.5-flash-lite` |
| `LLM_TIMEOUT` | Timeout in seconds, default 8 |

Model names change over time. During development `gemini-2.5-flash` was listed by the provider but returned 404, so the working model was found by testing several names. Keep the name in `LLM_MODEL` so it can be changed without touching the code. On the free tier, requests are rate limited, which is one more reason for the cache and the template fallback.

## 6. LLM evaluation (A7)

The evaluation harness is in `tests/llm_eval/`:

- `cases.json`: 8 fixed test cases (low, medium and high risk; mixed, all-raising and all-lowering features; cases with only two features).
- `checks.py`: the checks, as plain functions with no network access.
- `test_llm_eval.py`: offline tests of the checks, and a live test against the real LLM.

### Checks

| Check | A case fails when |
|---|---|
| Schema | The answer is not an object, `explanation` or `recommended_action` is missing or empty, or the explanation is longer than 800 characters |
| Only supplied features | The explanation mentions a feature that was not in the input |
| Direction | A sentence about features that all raise the risk says the risk is lowered, or the reverse |
| Numbers | The text contains a number that is not an input value or the risk percentage (a tolerance of 2 points is allowed on the percentage) |

A case passes only when all four checks pass. The live run requires at least 90 percent of the cases to pass (`EVAL_MIN_PASS`).

### Running

```bash
python3 -m pytest tests/llm_eval -v                       # offline, no key needed (runs in CI)
RUN_LLM_EVAL=1 python3 -m pytest tests/llm_eval -s -v     # live run, about 77 seconds
```

The live run waits 7 seconds between calls (`EVAL_DELAY`) to stay under the free-tier limit and retries on 503 errors. It writes the per-case results to `tests/llm_eval/last_run.json`.

### Result

Model `gemini-3.5-flash-lite`, prompt `v1`: **8 of 8 cases passed (100 percent)**. A manual read of three answers confirmed that the explanations matched the input values and directions.

### Limits

The checks are keyword heuristics. They catch invented features, invented numbers and flipped directions, but not every wrong sentence. Sentences that mix raising and lowering features are skipped. The recommended action is checked for format only. A prompt change should be saved as a new file (`prompts/v2.txt`) so two versions can be compared with the same cases.

## 7. Metrics (A5)

`GET /metrics` returns the Prometheus format and needs no key, so Prometheus can scrape it (`api:5000/metrics`).

| Metric | Type | Labels |
|---|---|---|
| `api_requests_total` | counter | method, endpoint, status |
| `api_request_latency_seconds` | histogram | endpoint |
| `api_errors_total` | counter | endpoint, status (status 400 and above) |
| `llm_latency_seconds` | histogram | none |
| `llm_fallback_total` | counter | none |
| `prediction_risk_total` | counter | category |

Notes:

- Labels use the route pattern (such as `/predict`), not the raw URL, and unknown paths are grouped as `unmatched`. This keeps the number of label values small.
- `llm_latency_seconds` is recorded only when the LLM was actually called, so a cached answer does not add to it.
- `llm_fallback_total` also counts responses when `LLM_PROVIDER=template`.
- Run Gunicorn with one worker and several threads (`--workers 1 --threads 4`). Each worker process keeps its own counters, so several workers would show only part of the numbers.

Example queries for Grafana:

```
rate(api_requests_total[1m])
histogram_quantile(0.95, rate(api_request_latency_seconds_bucket[5m]))
rate(llm_fallback_total[5m]) / rate(api_requests_total{endpoint="/predict"}[5m])
```

## 8. Feedback loop (A6)

`/feedback` appends `customer_id`, `actual_churn` (0 or 1) and a UTC timestamp to `data/feedback/feedback.csv`. The `customer_id` must be 1 to 64 characters from letters, digits, `-` and `_`. This also stops spreadsheet formulas (such as a value starting with `=`) from entering the file. The file is excluded from Git because it holds customer IDs. Writes are protected by a lock, and the ID is not logged.

`merge_feedback()` (in `app/feedback.py`) applies the labels on top of the raw dataset and writes `data/feedback/merged_raw.csv`. The latest label per customer wins, and IDs that are not in the dataset are counted as `unmatched`. The retraining DAG uses this function. Feedback can only relabel customers that already exist in the dataset.

## 9. Batch scoring and retraining (A8 and A10)

Both DAGs are thin wrappers. The work is done by plain functions in `app/batch.py` and `app/retrain.py`, which can be run and tested without Airflow.

### Nightly batch scoring (`batch_score_dag`)

- Runs every night at 02:00. Task 1 scores all customers in the raw dataset with the `production` model and keeps those with a probability of 0.7 or more. Task 2 uploads the file to S3.
- Output: `data/batch/high_risk_<date>.csv` with `customer_id`, `churn_probability`, `risk_category`, `model_version` and `scored_at`, sorted from highest to lowest probability.
- With `S3_BUCKET` set, the file is uploaded to `s3://<bucket>/high_risk/`. Without it, the file stays local and the task says so in its log.
- Test run: 7043 customers scored, 1783 of them high risk. Customer IDs are never written to the logs.

### Retraining (`retrain_dag`)

It is triggered by the drift DAG, or by hand. Steps:

1. **snapshot:** record the highest model version and back up the raw CSV, `dvc.lock` and `data/processed/`.
2. **merge_feedback:** write the feedback labels into the raw CSV.
3. **run_dvc_pipeline:** run the DVC stages `validate`, `preprocess`, `train_baseline`, `train_main` and `evaluate`, each with `dvc repro -s -f`. The `ingest` stage is skipped on purpose, because it would download the original file again and overwrite the feedback labels.
4. **evaluate_and_promote:** take the newest version registered by the pipeline, compare it with the current production version, and move the `production` alias only if the rule below is met. Optionally call `API_RELOAD_URL`.
5. **cleanup (always runs):** restore the raw CSV and `dvc.lock`, and restore `data/processed/` unless the new model went live. The API reads `preprocessor.joblib` and `X_train.npy` from there, so they must match the production model.

Promotion rule: the new ROC-AUC must beat production by more than `PROMOTE_MIN_AUC_GAIN` (0.001), and if F1 is available it must not fall by more than `PROMOTE_MAX_F1_DROP` (0.02). The compared score is `best_roc_auc` of the version's training run. The promoted version gets the tags `score_roc_auc`, `promoted_at` and `previous_production`.

Run options: `{"force": false}` retrains only when DVC sees changed inputs (the default is to always retrain), and `{"force_promote": true}` promotes even if the model is not better (for a demo).

If a run is killed before its cleanup, the backup stays in `.retrain_backup/` and the next run restores it first.

Test result (run outside Airflow on the real data): the feedback label was applied, all five stages ran in about 3.5 minutes, and version 5 (ROC-AUC 0.8474) was promoted over version 1 (0.8413). Afterwards the files were restored and the production alias was moved back to version 1 with the rollback script.

## 10. Known limitations

- **Different test splits.** The candidate and production scores come from different training runs. When the data changes, the train/test split can change too, so a small improvement may be noise. A stricter check would score both models on the same test rows.
- **The preprocessor is not versioned with the model.** The preprocessor is read from `data/processed/`, so after a promotion or a rollback the model and the preprocessor can come from different training runs. The effect was small in the tests, and the fix is to log the preprocessor as an artifact in every training run.
- **F1 is not logged** in the training runs, so the promotion rule currently uses ROC-AUC only.
- **Model loading** The loader reads the local preprocessor file first and asks the MLflow run only when the file is missing. This removed a delay of about 4 minutes, caused by MLflow retrying a download of a file that was never uploaded. The local file is used even if a run has its own copy, so the limitation above applies.
- **LLM checks are heuristics** (section 6), and the free tier of the hosted LLM is rate limited.
- **One Gunicorn worker** is needed for consistent metrics, and `/admin/reload` reloads only the container that receives the call.
- **Feedback only relabels** customers that already exist in the dataset.
- The Airflow DAGs were tested through their Python functions. Their first run inside Airflow happens on the deployed stack.
