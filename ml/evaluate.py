"""
Evaluation utilities: metrics report, feature importance, confusion matrix.
"""
import logging
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from ml.train import TrainResult

logger = logging.getLogger(__name__)


def classification_report_str(y_true, y_pred, y_proba) -> str:
    """Full classification report as a formatted string."""
    buf = StringIO()
    buf.write("=== Classification Report ===\n")
    buf.write(classification_report(y_true, y_pred, zero_division=0))
    buf.write(f"\nROC AUC: {roc_auc_score(y_true, y_proba):.4f}\n")
    cm = confusion_matrix(y_true, y_pred)
    buf.write(f"\nConfusion Matrix:\n{cm}\n")
    buf.write(f"  TN={cm[0,0]}  FP={cm[0,1]}\n")
    buf.write(f"  FN={cm[1,0]}  TP={cm[1,1]}\n")
    return buf.getvalue()


def feature_importance_df(result: TrainResult, top_n: int = 20) -> pd.DataFrame:
    """Return top-N feature importances from the final model."""
    if result.model is None:
        return pd.DataFrame(columns=["feature", "importance"])
    imp = result.model.feature_importances_
    df = pd.DataFrame({
        "feature": result.feature_names,
        "importance": imp,
    })
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def walkforward_summary_df(result: TrainResult) -> pd.DataFrame:
    """Walk-forward folds as a DataFrame for easy analysis."""
    rows = []
    for f in result.folds:
        rows.append({
            "fold": f.fold,
            "train_size": f.train_size,
            "test_size": f.test_size,
            "precision": f.precision,
            "recall": f.recall,
            "f1": f.f1,
            "roc_auc": f.roc_auc,
            "accuracy": f.accuracy,
            "pos_rate": f.pos_rate,
        })
    return pd.DataFrame(rows)


def print_full_report(result: TrainResult) -> str:
    """Print comprehensive training report."""
    lines = [result.summary(), ""]

    imp_df = feature_importance_df(result)
    if not imp_df.empty:
        lines.append("=== Top Feature Importances ===")
        for _, row in imp_df.iterrows():
            lines.append(f"  {row['feature']:30s}  {row['importance']:.4f}")

    wf_df = walkforward_summary_df(result)
    if not wf_df.empty:
        lines.append("")
        lines.append("=== Walk-Forward Stability ===")
        lines.append(f"  AUC std:       {wf_df['roc_auc'].std():.4f}")
        lines.append(f"  Precision std: {wf_df['precision'].std():.4f}")
        lines.append(f"  Worst AUC:     {wf_df['roc_auc'].min():.4f}")
        lines.append(f"  Best AUC:      {wf_df['roc_auc'].max():.4f}")

    report = "\n".join(lines)
    logger.info("\n%s", report)
    return report
