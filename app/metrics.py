import functools
import time

from flask import Response, g, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

API_REQUESTS = Counter("api_requests_total", "API requests", ["method", "endpoint", "status"])
API_LATENCY = Histogram(
    "api_request_latency_seconds", "API request latency in seconds", ["endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
API_ERRORS = Counter("api_errors_total", "API responses with status >= 400", ["endpoint", "status"])
LLM_LATENCY = Histogram(
    "llm_latency_seconds", "Latency of calls to the hosted LLM in seconds",
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16),
)
LLM_FALLBACK = Counter("llm_fallback_total", "Predictions answered with the template explanation")
PREDICTION_RISK = Counter("prediction_risk_total", "Predictions by risk category", ["category"])


def _time_llm(func):
    """Wrap the LLM call so its latency is recorded (success or failure)."""
    if getattr(func, "_timed", False):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            LLM_LATENCY.observe(time.perf_counter() - start)

    wrapper._timed = True
    return wrapper


def register_metrics(app):
    # Time the Gemini call without editing llm.py
    try:
        from app.explain import llm
        llm._call_gemini = _time_llm(llm._call_gemini)
    except Exception:  # noqa: BLE001
        app.logger.warning("Could not instrument LLM latency")

    @app.before_request
    def _start_timer():
        g._start = time.perf_counter()

    @app.after_request
    def _record(resp):
        # Use the route pattern, not the raw URL, to keep label cardinality low
        endpoint = request.url_rule.rule if request.url_rule else "unmatched"
        if endpoint == "/metrics":
            return resp

        status = str(resp.status_code)
        API_REQUESTS.labels(request.method, endpoint, status).inc()
        if hasattr(g, "_start"):
            API_LATENCY.labels(endpoint).observe(time.perf_counter() - g._start)
        if resp.status_code >= 400:
            API_ERRORS.labels(endpoint, status).inc()

        if resp.status_code == 200 and endpoint in ("/predict", "/predict/batch"):
            data = resp.get_json(silent=True) or {}
            if endpoint == "/predict":
                if data.get("risk_category"):
                    PREDICTION_RISK.labels(data["risk_category"]).inc()
                if data.get("explanation_source") == "template":
                    LLM_FALLBACK.inc()
            else:
                for item in data.get("predictions", []):
                    PREDICTION_RISK.labels(item.get("risk_category", "unknown")).inc()
        return resp

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)
