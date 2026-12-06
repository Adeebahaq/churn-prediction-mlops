import logging
import os
from typing import Dict, List

import numpy as np
import shap

logger = logging.getLogger(__name__)

BACKGROUND_PATH = os.getenv("BACKGROUND_PATH", "data/processed/X_train.npy")
BACKGROUND_SIZE = int(os.getenv("SHAP_BACKGROUND_SIZE", "100"))
TOP_K = int(os.getenv("SHAP_TOP_K", "5"))

_cache: Dict[str, dict] = {}  # model version -> {"explainer": ..., "columns": ...}


def _original_columns(preprocessor) -> List[str]:
    """For each column of the processed matrix, the original feature it came from."""
    cols: List[str] = []
    for _, transformer, columns in preprocessor.transformers_:
        if transformer == "drop" or transformer == "passthrough":
            continue
        if hasattr(transformer, "categories_"):  # OneHotEncoder
            for col, cats in zip(columns, transformer.categories_):
                cols.extend([col] * len(cats))
        else:  # StandardScaler
            cols.extend(list(columns))
    return cols


def _build(bundle) -> dict:
    model = bundle.model
    if hasattr(model, "coef_"):  # Logistic Regression
        background = np.load(BACKGROUND_PATH)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(background), size=min(BACKGROUND_SIZE, len(background)), replace=False)
        explainer = shap.LinearExplainer(model, background[idx])
    else:  # Random Forest or other tree model
        explainer = shap.TreeExplainer(model)
    columns = _original_columns(bundle.preprocessor)
    logger.info("SHAP explainer ready for model v%s (%s)", bundle.version, type(explainer).__name__)
    return {"explainer": explainer, "columns": columns}


def top_features(bundle, X, k: int = TOP_K) -> List[dict]:
    """X = processed matrix for ONE customer. Returns [{"feature": ..., "shap": ...}, ...]."""
    if bundle.version not in _cache:
        _cache.clear()  # a new model version replaces the old explainer
        _cache[bundle.version] = _build(bundle)
    item = _cache[bundle.version]

    values = item["explainer"].shap_values(X)
    if isinstance(values, list):  # older SHAP, tree models: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # newer SHAP, tree models: (rows, features, classes)
        values = values[:, :, 1]
    row = values[0]

    totals: Dict[str, float] = {}
    for col, v in zip(item["columns"], row):
        totals[col] = totals.get(col, 0.0) + float(v)

    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
    return [{"feature": name, "shap": round(val, 4)} for name, val in ranked]
