import argparse
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT = Path(os.getenv("PROJECT_DIR") or Path(__file__).resolve().parent.parent)
RAW_CSV = PROJECT / os.getenv("RAW_DATA_PATH", "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
BATCH_DIR = PROJECT / os.getenv("BATCH_DIR", "data/batch")
HIGH_THRESHOLD = float(os.getenv("RISK_HIGH", "0.7"))
MEDIUM_THRESHOLD = float(os.getenv("RISK_MEDIUM", "0.4"))

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]


def risk_category(p: float) -> str:
    if p >= HIGH_THRESHOLD:
        return "high"
    if p >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def load_customers(path=None):
    df = pd.read_csv(path or RAW_CSV)
    ids = df["customerID"].astype(str)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", float("nan")), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    return ids, df[FEATURE_COLUMNS]


def score_high_risk(output_dir=None) -> dict:
    load_dotenv(PROJECT / ".env", override=False)
    os.chdir(PROJECT)  
    from app.model_loader import load_bundle

    bundle = load_bundle()
    ids, df = load_customers()
    proba = bundle.model.predict_proba(bundle.preprocessor.transform(df))[:, 1]

    out = pd.DataFrame({"customer_id": ids.values, "churn_probability": proba.round(4)})
    out["risk_category"] = [risk_category(float(p)) for p in proba]
    out["model_version"] = str(bundle.version)
    out["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    high = out[out["risk_category"] == "high"].sort_values("churn_probability", ascending=False)
    out_dir = Path(output_dir or BATCH_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"high_risk_{datetime.now(timezone.utc):%Y-%m-%d}.csv"
    high.to_csv(path, index=False)

    summary = {
        "output_path": str(path),
        "scored": int(len(out)),
        "high_risk": int(len(high)),
        "risk_counts": {k: int(v) for k, v in out["risk_category"].value_counts().items()},
        "model_version": str(bundle.version),
    }
    logger.info("Batch scoring done: %s", {k: v for k, v in summary.items() if k != "output_path"})
    return summary


def upload_to_s3(path) -> dict:
    load_dotenv(PROJECT / ".env", override=False)
    bucket = os.getenv("S3_BUCKET")
    if not bucket:
        logger.warning("S3_BUCKET is not set, so the file stays local: %s", path)
        return {"uploaded": False, "reason": "S3_BUCKET not set", "path": str(path)}
    import boto3

    key = f"{os.getenv('S3_PREFIX', 'high_risk').strip('/')}/{Path(path).name}"
    boto3.client("s3").upload_file(str(path), bucket, key)
    logger.info("Uploaded to s3://%s/%s", bucket, key)
    return {"uploaded": True, "location": f"s3://{bucket}/{key}"}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true", help="also upload to S3")
    args = parser.parse_args()
    result = score_high_risk()
    print(result)
    if args.upload:
        print(upload_to_s3(result["output_path"]))