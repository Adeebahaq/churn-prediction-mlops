"""Evidently data-drift report (B5).

Compares reference (training data) vs current data and writes:
  reports/drift/drift_report.html   (human-readable)
  reports/drift/drift_summary.json  (machine-readable, used by the drift DAG)
and pushes `drift_share` to the Prometheus Pushgateway (for Grafana).

Examples:
  python monitoring/drift/drift_report.py --simulate          # fake drifted data (for the demo)
  python monitoring/drift/drift_report.py --current data/current/current.csv
"""
import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService",
           "PaymentMethod", "PaperlessBilling", "SeniorCitizen"]
OUT_DIR = Path("reports/drift")


def load(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[[c for c in COLUMNS if c in df.columns]].dropna()


def simulate_drift(df):
    """Make a clearly drifted copy: newer customers, higher bills, more month-to-month."""
    cur = df.sample(frac=0.5, random_state=1).copy()
    cur["tenure"] = (cur["tenure"] * 0.3).round()
    cur["MonthlyCharges"] = cur["MonthlyCharges"] * 1.4
    cur["TotalCharges"] = cur["tenure"] * cur["MonthlyCharges"]
    cur["Contract"] = "Month-to-month"
    return cur


def push_metric(value, gateway):
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
        reg = CollectorRegistry()
        Gauge("drift_share", "Share of drifted columns", registry=reg).set(value)
        push_to_gateway(gateway, job="drift_detection", registry=reg)
        print(f"pushed drift_share={value} to {gateway}")
    except Exception as exc:  # monitoring must never break the pipeline
        print(f"could not push to pushgateway ({exc}); continuing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=None)
    ap.add_argument("--current", default="data/current/current.csv")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--gateway", default=os.getenv("PUSHGATEWAY_URL", "localhost:9091"))
    args = ap.parse_args()

    ref_path = args.reference or sorted(glob.glob("data/raw/*.csv"))[0]
    reference = load(ref_path)
    current = simulate_drift(reference) if (args.simulate or not os.path.exists(args.current)) else load(args.current)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report.save_html(str(OUT_DIR / "drift_report.html"))
    result = report.as_dict()["metrics"][0]["result"]
    summary = {
        "dataset_drift": bool(result["dataset_drift"]),
        "drift_share": float(result["share_of_drifted_columns"]),
        "drifted_columns": int(result["number_of_drifted_columns"]),
        "total_columns": int(result["number_of_columns"]),
    }
    (OUT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    push_metric(summary["drift_share"], args.gateway)


if __name__ == "__main__":
    main()
