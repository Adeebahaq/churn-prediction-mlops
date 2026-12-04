import csv
import logging
import os
import re
import threading
from datetime import datetime, timezone

import pandas as pd
from flask import Blueprint, jsonify, request

try:
    from app.security import require_api_key  
except ImportError: 

    def require_api_key(func):
        return func


logger = logging.getLogger(__name__)

FEEDBACK_PATH = os.getenv("FEEDBACK_PATH", "data/feedback/feedback.csv")
RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv") 
MERGED_PATH = os.getenv("MERGED_PATH", "data/feedback/merged_raw.csv")
FIELDS = ["customer_id", "actual_churn", "received_at"]
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  

feedback_bp = Blueprint("feedback", __name__)
_lock = threading.Lock()


def _append(customer_id: str, actual_churn: int) -> None:
    os.makedirs(os.path.dirname(FEEDBACK_PATH) or ".", exist_ok=True)
    with _lock:
        is_new = not os.path.exists(FEEDBACK_PATH) or os.path.getsize(FEEDBACK_PATH) == 0
        with open(FEEDBACK_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(FIELDS)
            writer.writerow([customer_id, actual_churn, datetime.now(timezone.utc).isoformat()])


@feedback_bp.post("/feedback")
@require_api_key
def feedback():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error='Body must be {"customer_id": "...", "actual_churn": 0 or 1}'), 400

    customer_id = body.get("customer_id")
    actual = body.get("actual_churn")

    if not isinstance(customer_id, str) or not ID_PATTERN.match(customer_id):
        return jsonify(error="customer_id must be 1-64 characters: letters, digits, - or _"), 400
    if isinstance(actual, bool) or actual not in (0, 1):
        return jsonify(error="actual_churn must be 0 or 1"), 400

    try:
        _append(customer_id, int(actual))
    except OSError:
        logger.exception("Could not write feedback")  # the ID is not logged (privacy)
        return jsonify(error="Could not store feedback"), 500

    return jsonify(status="stored"), 201


def merge_feedback(raw_path: str = None, feedback_path: str = None, out_path: str = None) -> dict:
    raw_path = raw_path or RAW_DATA_PATH
    feedback_path = feedback_path or FEEDBACK_PATH
    out_path = out_path or MERGED_PATH

    raw = pd.read_csv(raw_path)
    if not os.path.exists(feedback_path):
        raw.to_csv(out_path, index=False)
        return {"feedback_rows": 0, "updated": 0, "unmatched": 0, "out_path": out_path}

    fb = pd.read_csv(feedback_path, dtype={"customer_id": str})
    fb = fb.sort_values("received_at").drop_duplicates("customer_id", keep="last")

    labels = dict(zip(fb["customer_id"], fb["actual_churn"].map({1: "Yes", 0: "No"})))
    known = raw["customerID"].isin(labels)
    raw.loc[known, "Churn"] = raw.loc[known, "customerID"].map(labels)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    raw.to_csv(out_path, index=False)
    result = {
        "feedback_rows": len(fb),
        "updated": int(known.sum()),
        "unmatched": len(fb) - int(known.sum()),
        "out_path": out_path,
    }
    logger.info("Feedback merged: %s", result)
    return result


if __name__ == "__main__":
    print(merge_feedback())