import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import joblib
import mlflow
import mlflow.artifacts
import mlflow.sklearn
from mlflow import MlflowClient

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "telco_churn_classifier")
ALIASES = ("production", "staging")
LOCAL_PREPROCESSOR = os.getenv("PREPROCESSOR_PATH", "data/processed/preprocessor.joblib")
LOCAL_FEATURES = os.getenv("FEATURE_NAMES_PATH", "data/processed/feature_names.json")


@dataclass
class ModelBundle:
    model: Any
    preprocessor: Any
    feature_names: Optional[List[str]]
    version: str
    alias: str


def _find_version(client: MlflowClient):
    for alias in ALIASES:
        try:
            return alias, client.get_model_version_by_alias(MODEL_NAME, alias)
        except Exception:  # noqa: BLE001 - alias not set
            logger.info("Alias '%s' not found for %s", alias, MODEL_NAME)
    raise RuntimeError(
        f"No 'production' or 'staging' alias on model '{MODEL_NAME}'. "
        "Set one in MLflow first."
    )


def _load_preprocessor(run_id: str):
    # 1) Preferred: logged next to the model, so both always match
    try:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="preprocessor/preprocessor.joblib"
        )
        logger.info("Preprocessor loaded from MLflow run %s", run_id)
        return joblib.load(path)
    except Exception:  # noqa: BLE001
        logger.info("Preprocessor not in MLflow run, using local file")
    # 2) Fallback: the DVC-tracked file
    if not Path(LOCAL_PREPROCESSOR).exists():
        raise FileNotFoundError(
            f"{LOCAL_PREPROCESSOR} not found. Run `dvc pull` first."
        )
    return joblib.load(LOCAL_PREPROCESSOR)


def load_bundle() -> ModelBundle:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    alias, version = _find_version(client)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")
    preprocessor = _load_preprocessor(version.run_id)

    feature_names = None
    if Path(LOCAL_FEATURES).exists():
        with open(LOCAL_FEATURES, "r", encoding="utf-8") as f:
            feature_names = json.load(f)

    logger.info("Loaded %s v%s via alias '%s'", MODEL_NAME, version.version, alias)
    return ModelBundle(model, preprocessor, feature_names, str(version.version), alias)
