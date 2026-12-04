import logging
import os
import pandas as pd
from flask import Flask, jsonify, request
from app.metrics import register_metrics
from app.feedback import feedback_bp
from app.model_loader import load_bundle
from app.explain.shap_utils import top_features
from app.explain.llm import explain

try:
    from app.security import require_api_key
except ImportError:  

    def require_api_key(func):
        return func


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
OPTIONAL = {"TotalCharges"} 
MAX_BATCH = 1000
HIGH_THRESHOLD = float(os.getenv("RISK_HIGH", "0.7"))
MEDIUM_THRESHOLD = float(os.getenv("RISK_MEDIUM", "0.4"))


def risk_category(p: float) -> str:
    if p >= HIGH_THRESHOLD:
        return "high"
    if p >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def to_frame(customers: list) -> pd.DataFrame:
    for i, c in enumerate(customers):
        if not isinstance(c, dict):
            raise ValueError(f"customer {i} must be an object")
        missing = [k for k in FEATURE_COLUMNS if k not in c and k not in OPTIONAL]
        if missing:
            raise ValueError(f"customer {i} is missing fields: {missing}")

    df = pd.DataFrame(customers)
    for col in ("tenure", "MonthlyCharges"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)

    if "TotalCharges" not in df:
        df["TotalCharges"] = float("nan")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", float("nan")), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])

    return df[FEATURE_COLUMNS]


def create_app() -> Flask:
    app = Flask(__name__)
    register_metrics(app)
    app.register_blueprint(feedback_bp)
    state = {"bundle": None}

    def get_bundle():
        if state["bundle"] is None:
            state["bundle"] = load_bundle()
        return state["bundle"]

    try:
        get_bundle()
    except Exception as exc: 
        logger.error("Model not loaded at startup: %s", exc)

    def score(df: pd.DataFrame):
        bundle = get_bundle()
        X = bundle.preprocessor.transform(df)
        return bundle, bundle.model.predict_proba(X)[:, 1], X

    @app.get("/health")
    def health():
        b = state["bundle"]
        return jsonify(
            status="ok" if b else "degraded",
            model_loaded=b is not None,
            model_version=b.version if b else None,
        )
    @app.post("/admin/reload")
    @require_api_key
    def reload_model():
        try:
            new_bundle = load_bundle() 
        except Exception as exc:  
            logger.exception("Reload failed")
            return jsonify(error=f"Reload failed, still serving the old model: {exc}"), 503
        state["bundle"] = new_bundle
        return jsonify(status="reloaded", model_version=new_bundle.version)
    @app.post("/predict")
    @require_api_key
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("customer"), dict):
            return jsonify(error='Body must be {"customer": {...}}'), 400
        try:
            df = to_frame([body["customer"]])
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        try:
            bundle, proba, X = score(df)
        except Exception as exc: 
            logger.exception("Prediction failed")
            return jsonify(error=f"Model unavailable: {exc}"), 503

        try:
            top = top_features(bundle, X)
        except Exception: 
            logger.exception("SHAP failed")
            top = []

        p = float(proba[0])
        risk = risk_category(p)
        text = explain(p, risk, top, body["customer"])  
        return jsonify(
            churn_probability=round(p, 4),
            risk_category=risk,
            model_version=bundle.version,
            top_features=top,
            explanation=text["explanation"],
            recommended_action=text["recommended_action"],
            explanation_source=text["explanation_source"],
        )

    @app.post("/predict/batch")
    @require_api_key
    def predict_batch():
        body = request.get_json(silent=True)
        customers = body.get("customers") if isinstance(body, dict) else None
        if not isinstance(customers, list) or not customers:
            return jsonify(error='Body must be {"customers": [{...}, ...]}'), 400
        if len(customers) > MAX_BATCH:
            return jsonify(error=f"Max {MAX_BATCH} customers per request"), 400
        try:
            df = to_frame(customers)
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        try:
            bundle, proba, _ = score(df)
        except Exception as exc:  
            logger.exception("Batch prediction failed")
            return jsonify(error=f"Model unavailable: {exc}"), 503

        return jsonify(
            model_version=bundle.version,
            predictions=[
                {"index": i, "churn_probability": round(float(p), 4), "risk_category": risk_category(float(p))}
                for i, p in enumerate(proba)
            ],
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))