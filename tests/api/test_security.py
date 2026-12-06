"""Unit tests for app/security.py. Self-contained: no model or MLflow needed."""
import pytest
from flask import Flask, jsonify

from app.security import require_api_key, strip_pii, validate_customer_payload


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret123")
    app = Flask(__name__)

    @app.route("/protected", methods=["POST"])
    @require_api_key
    def protected():
        return jsonify({"ok": True})

    return app.test_client()


def test_missing_key_is_401(client):
    assert client.post("/protected").status_code == 401


def test_wrong_key_is_401(client):
    assert client.post("/protected", headers={"X-API-Key": "nope"}).status_code == 401


def test_valid_key_passes(client):
    assert client.post("/protected", headers={"X-API-Key": "secret123"}).status_code == 200


def test_fails_closed_when_api_key_unset(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    app = Flask(__name__)

    @app.route("/p", methods=["POST"])
    @require_api_key
    def p():
        return "ok"

    assert app.test_client().post("/p", headers={"X-API-Key": ""}).status_code == 401


def test_validation_accepts_good_payload():
    payload = {"customer": {"tenure": 12, "MonthlyCharges": 70.35, "Contract": "Month-to-month"}}
    ok, err = validate_customer_payload(payload)
    assert ok and err is None


@pytest.mark.parametrize("payload", [
    None, {}, {"customer": "x"}, {"customer": {}},
    {"customer": {"tenure": -1}},
    {"customer": {"MonthlyCharges": "abc"}},
    {"customer": {"Contract": "Weekly"}},
])
def test_validation_rejects_bad_payload(payload):
    ok, err = validate_customer_payload(payload)
    assert not ok and err


def test_strip_pii_removes_ids():
    assert strip_pii({"customerID": "1", "tenure": 3}) == {"tenure": 3}
