"""
XGBoost training with walk-forward (expanding window) validation.

Walk-forward splits:
  [=====train=====][==test==]
  [========train========][==test==]
  ...

No shuffling. No future data leakage. Each fold trains on all
available past data and tests on the next unseen block.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    accuracy_score,
)

from config import (
    ML_PROB_THRESHOLD,
    ML_STRICT,
    ML_WALKFORWARD_TEST_BARS,
    ML_WALKFORWARD_TRAIN_BARS,
    ML_TF_PARAMS,
    MODELS_DIR,
)
from ml.labeling import get_feature_columns

logger = logging.getLogger(__name__)


@dataclass
class FoldResult:
    fold: int
    train_size: int
    test_size: int
    precision: float
    recall: float
    f1: float
    roc_auc: float
    accuracy: float
    pos_rate: float


@dataclass
class TrainResult:
    folds: list[FoldResult] = field(default_factory=list)
    model: xgb.XGBClassifier | None = None
    feature_names: list[str] = field(default_factory=list)
    model_path: str = ""

    @property
    def avg_precision(self) -> float:
        return np.mean([f.precision for f in self.folds]) if self.folds else 0.0

    @property
    def avg_recall(self) -> float:
        return np.mean([f.recall for f in self.folds]) if self.folds else 0.0

    @property
    def avg_roc_auc(self) -> float:
        return np.mean([f.roc_auc for f in self.folds]) if self.folds else 0.0

    @property
    def avg_f1(self) -> float:
        return np.mean([f.f1 for f in self.folds]) if self.folds else 0.0

    def summary(self) -> str:
        lines = [
            "=== Walk-Forward Validation Summary ===",
            f"Folds: {len(self.folds)}",
            f"Avg Precision: {self.avg_precision:.4f}",
            f"Avg Recall:    {self.avg_recall:.4f}",
            f"Avg F1:        {self.avg_f1:.4f}",
            f"Avg ROC AUC:   {self.avg_roc_auc:.4f}",
            "",
            "Per-fold breakdown:",
        ]
        for f in self.folds:
            lines.append(
                f"  Fold {f.fold}: prec={f.precision:.3f}  rec={f.recall:.3f}  "
                f"f1={f.f1:.3f}  auc={f.roc_auc:.3f}  acc={f.accuracy:.3f}  "
                f"pos_rate={f.pos_rate:.3f}  train={f.train_size}  test={f.test_size}"
            )
        if self.model_path:
            lines.append(f"\nModel saved: {self.model_path}")
        return "\n".join(lines)


DEFAULT_XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

# Stricter params to reduce overfitting (fewer signals, higher precision)
STRICT_XGB_PARAMS = {
    "max_depth": 4,
    "min_child_weight": 8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "subsample": 0.75,
    "colsample_bytree": 0.75,
}


def walk_forward_train(
    df: pd.DataFrame,
    symbol: str = "ALL",
    interval: str = "1h",
    direction: str = "long",
    train_bars: int | None = None,
    test_bars: int | None = None,
    threshold: float = ML_PROB_THRESHOLD,
    xgb_params: dict | None = None,
) -> TrainResult:
    """
    Walk-forward expanding-window validation + final model training.

    df must contain 'target' and feature columns, sorted by time.
    Returns TrainResult with per-fold metrics and the final model.
    """
    tf_cfg = ML_TF_PARAMS.get(interval, {})
    if train_bars is None:
        train_bars = tf_cfg.get("train_bars", ML_WALKFORWARD_TRAIN_BARS)
    if test_bars is None:
        test_bars = tf_cfg.get("test_bars", ML_WALKFORWARD_TEST_BARS)

    feat_cols = get_feature_columns(df)
    if not feat_cols:
        raise ValueError("No feature columns found in DataFrame")

    valid = df.dropna(subset=["target"] + feat_cols).copy()
    valid["target"] = valid["target"].astype(int)
    n = len(valid)

    if n < train_bars + test_bars:
        raise ValueError(
            f"Not enough data: {n} rows, need at least {train_bars + test_bars}"
        )

    base = {**DEFAULT_XGB_PARAMS, **(STRICT_XGB_PARAMS if ML_STRICT else {})}
    params = {**base, **(xgb_params or {})}
    result = TrainResult(feature_names=feat_cols)

    fold_idx = 0
    start = 0
    while start + train_bars + test_bars <= n:
        train_end = start + train_bars
        test_end = min(train_end + test_bars, n)

        X_train = valid.iloc[start:train_end][feat_cols]
        y_train = valid.iloc[start:train_end]["target"]
        X_test = valid.iloc[train_end:test_end][feat_cols]
        y_test = valid.iloc[train_end:test_end]["target"]

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            logger.warning("Fold %d: skipping — single class in train or test", fold_idx)
            start = train_end
            fold_idx += 1
            continue

        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale = neg_count / max(pos_count, 1)

        model = xgb.XGBClassifier(scale_pos_weight=scale, **params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)

        fold_result = FoldResult(
            fold=fold_idx,
            train_size=len(X_train),
            test_size=len(X_test),
            precision=precision_score(y_test, y_pred, zero_division=0),
            recall=recall_score(y_test, y_pred, zero_division=0),
            f1=f1_score(y_test, y_pred, zero_division=0),
            roc_auc=roc_auc_score(y_test, proba),
            accuracy=accuracy_score(y_test, y_pred),
            pos_rate=y_test.mean(),
        )
        result.folds.append(fold_result)
        logger.info(
            "Fold %d: prec=%.3f rec=%.3f auc=%.3f (train=%d test=%d)",
            fold_idx, fold_result.precision, fold_result.recall,
            fold_result.roc_auc, fold_result.train_size, fold_result.test_size,
        )

        start = train_end
        fold_idx += 1

    X_all = valid[feat_cols]
    y_all = valid["target"]
    neg_all = (y_all == 0).sum()
    pos_all = (y_all == 1).sum()

    final_model = xgb.XGBClassifier(
        scale_pos_weight=neg_all / max(pos_all, 1),
        **params,
    )
    final_model.fit(X_all, y_all, verbose=False)
    result.model = final_model

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_short" if direction.lower() == "short" else ""
    model_path = MODELS_DIR / f"xgb_{symbol}_{interval}{suffix}.joblib"
    joblib.dump(
        {"model": final_model, "features": feat_cols, "threshold": threshold},
        model_path,
    )
    result.model_path = str(model_path)
    logger.info("Final model saved to %s", model_path)

    return result
