"""Integration tests against a RUNNING API (contract in DEPLOYMENT_PLAN.md section 3.2).

Run locally:   API_BASE_URL=http://localhost:5000 API_KEY=yourkey pytest tests/api -v
Skipped automatically when the API is not reachable (so CI stays green before deploy).
"""
import os

import pytest
import requests

BASE = os.getenv("API_BASE_URL", "http://localhost:5000")
KEY = os.getenv("API_KEY", "")
HEADERS = {"X-API-Key": KEY}

SAMPLE = {"customer": {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35, "TotalCharges": 844.2,
}}


def _api_up():
    try:
        return requests.get(f"{BASE}/health", timeout=3).status_code == 200
    except requests.RequestException:
        return False


pytestmark = pytest.mark.skipif(not _api_up(), reason="API not reachable")


def test_health():
    assert requests.get(f"{BASE}/health", timeout=5).status_code == 200


def test_predict_requires_key():
    assert requests.post(f"{BASE}/predict", json=SAMPLE, timeout=10).status_code == 401


def test_predict_contract():
    r = requests.post(f"{BASE}/predict", json=SAMPLE, headers=HEADERS, timeout=60)
    assert r.status_code == 200
    body = r.json()
    for field in ["churn_probability", "risk_category", "model_version", "top_features",
                  "explanation", "recommended_action", "explanation_source"]:
        assert field in body, f"missing {field}"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_category"] in {"low", "medium", "high"}
    assert body["explanation_source"] in {"llm", "cache", "template"}
    assert all({"feature", "shap"} <= set(f) for f in body["top_features"])


def test_predict_rejects_bad_input():
    r = requests.post(f"{BASE}/predict", json={"customer": {"tenure": -5}}, headers=HEADERS, timeout=10)
    assert r.status_code == 400


def test_feedback():
    r = requests.post(f"{BASE}/feedback", json={"customer_id": "TEST-0001", "actual_churn": 1},
                      headers=HEADERS, timeout=10)
    assert r.status_code in (200, 201)


def test_metrics_exposed():
    text = requests.get(f"{BASE}/metrics", timeout=5).text
    assert "api_requests_total" in text
