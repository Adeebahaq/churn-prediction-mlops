"""Security helpers (Track B / B10): API key auth, input validation, privacy-safe logging.

Usage in app (Track A):
    from app.security import require_api_key, validate_customer_payload, strip_pii, setup_safe_logging

    @app.route("/predict", methods=["POST"])
    @require_api_key
    def predict():
        ok, err = validate_customer_payload(request.get_json(silent=True))
        if not ok:
            return jsonify({"error": err}), 400
        ...
"""
import functools
import hmac
import logging
import os
import re

from flask import jsonify, request

PII_KEYS = {"customerid", "customer_id", "name", "phone", "email", "address"}

CATEGORICAL_ALLOWED = {
    "Contract": {"Month-to-month", "One year", "Two year"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "gender": {"Male", "Female"},
}
NUMERIC_RANGES = {
    "tenure": (0, 120),
    "MonthlyCharges": (0, 1000),
    "TotalCharges": (0, 100000),
    "SeniorCitizen": (0, 1),
}


def require_api_key(fn):
    """Reject requests without a valid X-API-Key header (401). Fails closed if API_KEY unset."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        expected = os.getenv("API_KEY", "")
        provided = request.headers.get("X-API-Key", "")
        if not expected or not hmac.compare_digest(provided.encode(), expected.encode()):
            return jsonify({"error": "unauthorized"}), 401
        return fn(*args, **kwargs)

    return wrapper


def validate_customer_payload(payload):
    """Return (True, None) if payload matches {"customer": {...}} contract, else (False, message)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("customer"), dict):
        return False, "body must be JSON like {'customer': {...}}"
    customer = payload["customer"]
    if not customer:
        return False, "customer must not be empty"
    for key, (lo, hi) in NUMERIC_RANGES.items():
        if key in customer:
            value = customer[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False, f"{key} must be a number"
            if not lo <= value <= hi:
                return False, f"{key} must be between {lo} and {hi}"
    for key, allowed in CATEGORICAL_ALLOWED.items():
        if key in customer and customer[key] not in allowed:
            return False, f"{key} must be one of {sorted(allowed)}"
    return True, None


def strip_pii(customer):
    """Drop identifying keys before sending data to the LLM or logs."""
    return {k: v for k, v in customer.items() if k.lower() not in PII_KEYS}


class _RedactFilter(logging.Filter):
    _id_pattern = re.compile(r"\b\d{4}-[A-Z]{5}\b")  # Telco customerID, e.g. 7590-VHVEG

    def filter(self, record):
        record.msg = self._id_pattern.sub("[REDACTED_ID]", str(record.msg))
        return True


def setup_safe_logging(level=logging.INFO):
    """Call once at app start: redacts customer IDs from every log line."""
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        root.addHandler(logging.StreamHandler())
    for handler in root.handlers:
        handler.addFilter(_RedactFilter())
