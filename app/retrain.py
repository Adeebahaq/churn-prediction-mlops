import argparse
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

PROJECT = Path(os.getenv("PROJECT_DIR") or Path(__file__).resolve().parent.parent)
MODEL_NAME = os.getenv("MODEL_NAME", "telco_churn_classifier")
ALIAS = "production"
RAW_CSV = PROJECT / os.getenv("RAW_DATA_PATH", "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
PROCESSED = PROJECT / "data/processed"
DVC_LOCK = PROJECT / "dvc.lock"
FEEDBACK = PROJECT / os.getenv("FEEDBACK_PATH", "data/feedback/feedback.csv")
MERGED = PROJECT / os.getenv("MERGED_PATH", "data/feedback/merged_raw.csv")
# ingest is skipped on purpose: it would download the original file again and overwrite the feedback labels
BACKUP = PROJECT / ".retrain_backup"  # fixed place, so a killed run can be repaired by the next one
STAGES = ["validate", "preprocess", "train_baseline", "train_main", "evaluate"]

MIN_AUC_GAIN = float(os.getenv("PROMOTE_MIN_AUC_GAIN", "0.001"))  # new ROC-AUC must beat production by more than this
MAX_F1_DROP = float(os.getenv("PROMOTE_MAX_F1_DROP", "0.02"))   # ...and F1 may not fall by more than this


# ---------------------------------------------------------------- registry helpers
def _client() -> MlflowClient:
    load_dotenv(PROJECT / ".env", override=False)
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not set")
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def _versions(client) -> list:
    return sorted(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))


def _production_version(client):
    try:
        return int(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
    except MlflowException:
        return None


def _metric(metrics: dict, names):
    """Find a metric by name, also accepting prefixes such as test_ or val_."""
    for name in names:
        for prefix in ("", "test_", "val_", "eval_"):
            if prefix + name in metrics:
                return float(metrics[prefix + name])
    for key, value in metrics.items():
        if any(key.lower().endswith(name) for name in names):
            return float(value)
    return None


def _run_metrics(client, version: int) -> dict:
    mv = client.get_model_version(MODEL_NAME, str(version))
    if not mv.run_id:
        return {}
    try:
        return dict(client.get_run(mv.run_id).data.metrics)
    except MlflowException:
        return {}


def version_scores(client, version: int) -> dict:
    """ROC-AUC and F1 of a version: from its tags if set, otherwise from the training run.

    The runs log baseline_roc_auc, main_roc_auc and best_roc_auc. The registered model is the best one,
    so best_roc_auc is the right value. F1 is not logged, so the F1 check is skipped when it is missing.
    """
    tags = client.get_model_version(MODEL_NAME, str(version)).tags or {}
    metrics = _run_metrics(client, version)
    if "score_roc_auc" in tags:
        auc = float(tags["score_roc_auc"])
    else:
        auc = _metric(metrics, ["best_roc_auc", "roc_auc", "auc"])
    f1 = float(tags["score_f1"]) if "score_f1" in tags else _metric(metrics, ["f1_score", "f1"])
    return {"roc_auc": auc, "f1": f1}


def decide(candidate: dict, production: dict, force: bool = False):
    """Return (promote?, reason). ROC-AUC must improve and F1 must not fall by more than MAX_F1_DROP."""
    if force:
        return True, "forced by dag_run.conf"
    c_auc, p_auc = candidate["roc_auc"], production["roc_auc"]
    if c_auc is None or p_auc is None:
        return False, f"cannot compare, ROC-AUC missing (candidate={c_auc}, production={p_auc})"
    if c_auc - p_auc <= MIN_AUC_GAIN:
        return False, f"ROC-AUC did not improve (candidate {c_auc:.4f} vs production {p_auc:.4f})"
    c_f1, p_f1 = candidate["f1"], production["f1"]
    if c_f1 is not None and p_f1 is not None and c_f1 < p_f1 - MAX_F1_DROP:
        return False, f"F1 fell too much (candidate {c_f1:.4f} vs production {p_f1:.4f})"
    return True, f"ROC-AUC improved from {p_auc:.4f} to {c_auc:.4f}"


# ---------------------------------------------------------------- DAG steps
def _restore(backup: Path, restore_processed: bool) -> None:
    for target in (RAW_CSV, DVC_LOCK):
        saved = backup / target.name
        if saved.exists():
            shutil.copy2(saved, target)
    if restore_processed and (backup / "processed").exists():
        # the API uses preprocessor.joblib and X_train.npy from here, so they must match the production model
        shutil.copytree(backup / "processed", PROCESSED, dirs_exist_ok=True)


def _recover_interrupted(client) -> None:
    """A previous run was killed before its cleanup: put its files back before starting."""
    if not BACKUP.exists():
        return
    try:
        state = json.loads((BACKUP / "state.json").read_text())
    except Exception:  # noqa: BLE001
        state = {}
    logger.warning("Found the backup of an interrupted retraining run. Restoring its files first.")
    # data/processed is restored only if production still points to the model it belonged to
    _restore(BACKUP, restore_processed=state.get("production_before") == _production_version(client))
    shutil.rmtree(BACKUP, ignore_errors=True)


def snapshot() -> dict:
    """Remember the registry state and back up the files the pipeline will overwrite."""
    client = _client()
    _recover_interrupted(client)
    versions = _versions(client)
    production = _production_version(client)
    BACKUP.mkdir(parents=True)
    for src in (RAW_CSV, DVC_LOCK):
        if src.exists():
            shutil.copy2(src, BACKUP / src.name)
    if PROCESSED.exists():
        shutil.copytree(PROCESSED, BACKUP / "processed")
    (BACKUP / "state.json").write_text(json.dumps({"production_before": production}))
    info = {
        "max_version_before": max(versions) if versions else 0,
        "production_before": production,
        "backup_dir": str(BACKUP),
    }
    logger.info("Snapshot: %s", info)
    return info


def apply_feedback() -> dict:
    """Write feedback labels into the raw CSV (the original is restored by cleanup())."""
    from app.feedback import merge_feedback

    MERGED.parent.mkdir(parents=True, exist_ok=True)
    result = merge_feedback(raw_path=str(RAW_CSV), feedback_path=str(FEEDBACK), out_path=str(MERGED))
    if result["updated"] > 0:
        shutil.copyfile(MERGED, RAW_CSV)
    logger.info("Feedback: %s", result)
    return {k: v for k, v in result.items() if k != "out_path"}


def run_pipeline(force: bool = True) -> None:
    """Run the DVC stages one by one. force=True retrains even when DVC sees no input change."""
    for stage in STAGES:
        cmd = ["dvc", "repro", "-s"] + (["-f"] if force else []) + [stage]
        logger.info("Running: %s", " ".join(cmd))
        proc = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"dvc repro failed at '{stage}':\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")


def reload_api() -> str:
    """Ask the running API to load the new production model (optional)."""
    url = os.getenv("API_RELOAD_URL")
    if not url:
        return "skipped (API_RELOAD_URL not set)"
    try:
        import requests

        r = requests.post(url, headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=30)
        return f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001
        return f"failed ({type(exc).__name__}); restart the API to load the new model"


def evaluate_and_promote(snap: dict, force_promote: bool = False) -> dict:
    """Compare the newly registered version with production and move the alias only if it is better."""
    client = _client()
    new = [v for v in _versions(client) if v > snap["max_version_before"]]
    if not new:
        return {"promoted": False, "reason": "the pipeline registered no new model version"}

    candidate, production = max(new), _production_version(client)
    cand_scores = version_scores(client, candidate)
    if production is None:
        promote, reason, prod_scores = True, "there is no production version yet", None
    else:
        prod_scores = version_scores(client, production)
        promote, reason = decide(cand_scores, prod_scores, force_promote)

    result = {"promoted": promote, "reason": reason, "candidate": candidate, "production_before": production,
              "candidate_scores": cand_scores, "production_scores": prod_scores}
    if promote:
        for name, value in cand_scores.items():
            if value is not None:
                client.set_model_version_tag(MODEL_NAME, str(candidate), f"score_{name}", f"{value:.6f}")
        client.set_model_version_tag(MODEL_NAME, str(candidate), "promoted_at", datetime.now(timezone.utc).isoformat())
        if production is not None:
            client.set_model_version_tag(MODEL_NAME, str(candidate), "previous_production", str(production))
        client.set_registered_model_alias(MODEL_NAME, ALIAS, str(candidate))
        now = int(client.get_model_version_by_alias(MODEL_NAME, ALIAS).version)
        if now != candidate:
            raise RuntimeError(f"alias check failed: production is {now}, expected {candidate}")
        result["api_reload"] = reload_api()
    logger.info("Retrain result: %s", result)
    return result


def cleanup(snap, promoted: bool) -> None:
    """Restore the raw CSV and dvc.lock. Restore data/processed too unless the new model went live."""
    if not snap:
        return
    backup = Path(snap["backup_dir"])
    if not backup.exists():
        return
    _restore(backup, restore_processed=not promoted)
    shutil.rmtree(backup, ignore_errors=True)


# ---------------------------------------------------------------- command line
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    client = _client()
    versions, prod = _versions(client), _production_version(client)
    if args.inspect:
        for v in versions:
            tag = " (production)" if v == prod else ""
            print(f"v{v}{tag}: {version_scores(client, v)}")
            print(f"    metric names in its run: {sorted(_run_metrics(client, v))}")
    if args.dry_run:
        newest = max(versions)
        if prod is None or newest == prod:
            print(f"Newest version is v{newest}, production is v{prod}: nothing to compare.")
        else:
            ok, why = decide(version_scores(client, newest), version_scores(client, prod))
            print(f"Would {'PROMOTE' if ok else 'NOT promote'} v{newest} over v{prod}: {why}")
