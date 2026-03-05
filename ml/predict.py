"""
Inference: load saved model and predict on new data.
Model cache: avoid repeated disk I/O per scan.
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import ML_PROB_THRESHOLD, MODELS_DIR

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str, str], dict] = {}


def load_model(symbol: str, interval: str = "1h", direction: str = "long") -> dict:
    """
    Load saved model artifact for (symbol, interval, direction).
    direction: "long" | "short". long -> xgb_{s}_{i}.joblib, short -> xgb_{s}_{i}_short.joblib
    """
    key = (symbol, interval, direction.lower())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    suffix = "_short" if direction.lower() == "short" else ""
    path = MODELS_DIR / f"xgb_{symbol}_{interval}{suffix}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No model for {symbol}/{interval} {direction}: {path}")
    artifact = joblib.load(path)
    _MODEL_CACHE[key] = artifact
    logger.info("Loaded model from %s (cached)", path)
    return artifact


def predict_proba(
    df: pd.DataFrame,
    symbol: str,
    interval: str = "1h",
    direction: str = "long",
) -> pd.DataFrame:
    """
    Add prediction columns: ml_proba_{direction}, ml_signal_{direction}.
    direction="long" -> ml_proba_long, ml_signal_long (backward compat: also ml_proba, ml_signal)
    """
    dir_low = direction.lower()
    proba_col = f"ml_proba_{dir_low}"
    signal_col = f"ml_signal_{dir_low}"

    artifact = load_model(symbol, interval, direction)
    model = artifact["model"]
    feat_cols = artifact["features"]
    threshold = artifact.get("threshold", ML_PROB_THRESHOLD)

    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = X.notna().all(axis=1)

    out = df.copy()
    out[proba_col] = np.nan
    out[signal_col] = 0

    if valid_mask.sum() > 0:
        proba = model.predict_proba(X.loc[valid_mask].astype(float))[:, 1]
        out.loc[valid_mask, proba_col] = proba
        out.loc[valid_mask, signal_col] = (proba >= threshold).astype(int)

    n_signals = int(out[signal_col].sum())
    if dir_low == "long":
        out["ml_proba"] = out[proba_col]
        out["ml_signal"] = out[signal_col]
    logger.info(
        "Predictions %s/%s %s: %d rows, %d signals (threshold=%.2f)",
        symbol, interval, direction.upper(), len(out), n_signals, threshold,
    )
    return out
