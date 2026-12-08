"""Separated evaluation metrics and split comparison for A26 baseline risk models."""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .baseline_models import TrainedRiskModelBundle, extract_feature_matrix
from .config import TARGET_COLUMN


def evaluate_binary_risk_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute discrimination, calibration, and confusion metrics for binary risk labels."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_hat = (yp >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc = round(float(roc_auc_score(yt, yp)), 4) if has_both_classes else None
    pr_auc = round(float(average_precision_score(yt, yp)), 4) if has_both_classes else None
    tn, fp, fn, tp = confusion_matrix(yt, y_hat, labels=[0, 1]).ravel()

    return {
        "samples": int(len(yt)),
        "positive_count": int((yt == 1).sum()),
        "positive_rate": round(float(np.mean(yt)), 4),
        "predicted_positive_rate": round(float(np.mean(y_hat)), 4),
        "mean_predicted_score": round(float(np.mean(yp)), 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 4),
        "accuracy": round(float(accuracy_score(yt, y_hat)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, y_hat)), 4),
        "precision_pos": round(float(precision_score(yt, y_hat, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(yt, y_hat, zero_division=0)), 4),
        "f1_pos": round(float(f1_score(yt, y_hat, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_models_on_splits(
    bundles: Dict[str, TrainedRiskModelBundle],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_schema: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate trained risk bundles plus prevalence dummy reference across train/val/test."""
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    train_prevalence = float(np.mean(y_train))

    split_dfs = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    # 1. Prevalence Reference Baseline (predicts constant train positive rate, 0 discrimination)
    ref_splits: Dict[str, Any] = {}
    for split_name, sdf in split_dfs.items():
        ys = sdf[TARGET_COLUMN].to_numpy(dtype=np.int64)
        dummy_probs = np.full(len(ys), train_prevalence, dtype=np.float64)
        metrics = evaluate_binary_risk_predictions(ys, dummy_probs)
        ref_splits[split_name] = metrics
        rows.append(
            {
                "Model": "Prevalence Reference",
                "Split": split_name,
                **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
            }
        )
    details["prevalence_reference"] = {
        "model_identifier": "prevalence_reference",
        "splits": ref_splits,
    }

    # 2. Trained A26 ML Models
    for model_id, bundle in bundles.items():
        m_splits: Dict[str, Any] = {}
        for split_name, sdf in split_dfs.items():
            x_s = extract_feature_matrix(sdf, feature_schema)
            y_s = sdf[TARGET_COLUMN].to_numpy(dtype=np.int64)
            probs = bundle.estimator.predict_proba(x_s)[:, 1].astype(np.float64)
            metrics = evaluate_binary_risk_predictions(y_s, probs)
            m_splits[split_name] = metrics
            rows.append(
                {
                    "Model": model_id,
                    "Split": split_name,
                    **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
                }
            )
        details[model_id] = {
            "model_identifier": model_id,
            "model_version": bundle.model_version,
            "artifact_path": str(bundle.artifact_path),
            "splits": m_splits,
        }

    return rows, details
