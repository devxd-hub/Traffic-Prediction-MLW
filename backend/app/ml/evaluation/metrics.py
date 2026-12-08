"""Reusable scikit-learn backed evaluation functions for Regression, Classification, and Anomaly Detection."""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from .schemas import EvaluationRecord, EvaluationValidationError, UnsupportedEvaluationError


def _as_1d_float_array(arr: Any, name: str) -> np.ndarray:
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationValidationError(f"'{name}' cannot be converted to float array: {exc}") from exc
    if out.ndim == 0:
        raise EvaluationValidationError(f"'{name}' must be at least 1D.")
    return out.reshape(-1)


def _validate_same_shape_1d(y_true: Any, y_pred: Any, pred_name: str = "y_pred") -> Tuple[np.ndarray, np.ndarray]:
    yt_raw = np.asarray(y_true)
    yp_raw = np.asarray(y_pred)
    if yt_raw.shape != yp_raw.shape:
        raise EvaluationValidationError(
            f"Shape mismatch: y_true shape {yt_raw.shape} != {pred_name} shape {yp_raw.shape}."
        )
    yt = _as_1d_float_array(yt_raw, "y_true")
    yp = _as_1d_float_array(yp_raw, pred_name)
    if yt.size == 0:
        raise EvaluationValidationError("Evaluation arrays cannot be empty.")
    return yt, yp


# ==============================================================================
# 1. REGRESSION EVALUATION (Traffic Forecasting)
# ==============================================================================


def evaluate_regression(
    y_true: Any,
    y_pred: Any,
    *,
    model_name: str,
    model_version: str,
    dataset_reference: str,
    evaluation_split: str,
    target: str = "traffic_speed",
    horizon_minutes: Optional[int] = None,
    zero_is_missing: bool = False,
    y_baseline_pred: Optional[Any] = None,
    baseline_name: str = "baseline",
) -> EvaluationRecord:
    """Compute sklearn MAE, MSE, RMSE, R^2, Explained Variance, and safe non-zero MAPE."""
    yt, yp = _validate_same_shape_1d(y_true, y_pred, "y_pred")
    warnings: List[str] = []

    if np.any(~np.isfinite(yp)):
        raise EvaluationValidationError("Missing or non-finite values found in y_pred.")

    valid = np.isfinite(yt)
    if zero_is_missing:
        valid &= yt > 0.0
    masked_count = int((~valid).sum())
    if not np.any(valid):
        raise EvaluationValidationError("No valid targets remain after missing-value filtering.")

    yt_v = yt[valid]
    yp_v = yp[valid]

    mae = float(mean_absolute_error(yt_v, yp_v))
    mse = float(mean_squared_error(yt_v, yp_v))
    rmse = float(root_mean_squared_error(yt_v, yp_v))
    ev_var = float(explained_variance_score(yt_v, yp_v)) if np.unique(yt_v).size > 1 else None
    r2 = float(r2_score(yt_v, yp_v)) if np.unique(yt_v).size > 1 else None
    if r2 is None:
        warnings.append("r2_and_explained_variance_undefined_for_constant_targets")

    # Compute MAPE strictly on non-zero ground-truth targets
    nz_mask = np.abs(yt_v) > 1e-8
    zero_target_count = int((~nz_mask).sum())
    if np.any(nz_mask):
        mape_pct = float(mean_absolute_percentage_error(yt_v[nz_mask], yp_v[nz_mask]) * 100.0)
        if zero_target_count > 0:
            warnings.append(
                f"mape_excluded_{zero_target_count}_zero_targets_to_prevent_division_by_zero"
            )
    else:
        mape_pct = None
        warnings.append("mape_undefined_all_valid_targets_are_zero")

    metrics_dict: Dict[str, Any] = {
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "r2": round(r2, 6) if r2 is not None else None,
        "explained_variance": round(ev_var, 6) if ev_var is not None else None,
        "mape_pct": round(mape_pct, 6) if mape_pct is not None else None,
        "evaluated_count": int(yt_v.size),
        "masked_count": masked_count,
        "zero_target_count": zero_target_count,
    }

    baseline_cmp: Optional[Dict[str, Any]] = None
    if y_baseline_pred is not None:
        _, yb = _validate_same_shape_1d(y_true, y_baseline_pred, "y_baseline_pred")
        if np.any(~np.isfinite(yb[valid])):
            raise EvaluationValidationError("Missing/non-finite predictions in y_baseline_pred on valid rows.")
        yb_v = yb[valid]
        b_mae = float(mean_absolute_error(yt_v, yb_v))
        b_rmse = float(root_mean_squared_error(yt_v, yb_v))
        d_mae = b_mae - mae
        pct_mae = (d_mae / b_mae * 100.0) if b_mae > 1e-12 else 0.0
        baseline_cmp = {
            "baseline_name": baseline_name,
            "baseline_mae": round(b_mae, 6),
            "baseline_rmse": round(b_rmse, 6),
            "mae_improvement": round(d_mae, 6),
            "mae_improvement_pct": round(pct_mae, 4),
            "rmse_improvement": round(b_rmse - rmse, 6),
            "beats_baseline_mae": bool(mae < b_mae),
            "beats_baseline_rmse": bool(rmse < b_rmse),
        }

    return EvaluationRecord(
        model_name=model_name,
        model_version=model_version,
        task="traffic_forecasting_regression",
        dataset_reference=dataset_reference,
        evaluation_split=evaluation_split,
        target=target,
        horizon_minutes=horizon_minutes,
        metrics=metrics_dict,
        baseline_comparison=baseline_cmp,
        warnings=tuple(warnings),
    )


def evaluate_multi_horizon_regression(
    predictions_by_horizon: Mapping[int, Tuple[Any, Any]],
    *,
    model_name: str,
    model_version: str,
    dataset_reference: str,
    evaluation_split: str,
    target: str = "traffic_speed",
    zero_is_missing: bool = False,
    baseline_by_horizon: Optional[Mapping[int, Any]] = None,
    baseline_name: str = "Persistence",
) -> List[EvaluationRecord]:
    """Evaluate only the horizons actually trained/supplied for a regression model."""
    if not predictions_by_horizon:
        raise EvaluationValidationError("predictions_by_horizon cannot be empty.")
    records: List[EvaluationRecord] = []
    for h_min in sorted(predictions_by_horizon.keys()):
        yt, yp = predictions_by_horizon[h_min]
        yb = baseline_by_horizon.get(h_min) if baseline_by_horizon else None
        records.append(
            evaluate_regression(
                yt,
                yp,
                model_name=model_name,
                model_version=model_version,
                dataset_reference=dataset_reference,
                evaluation_split=evaluation_split,
                target=target,
                horizon_minutes=int(h_min),
                zero_is_missing=zero_is_missing,
                y_baseline_pred=yb,
                baseline_name=baseline_name,
            )
        )
    return records


# ==============================================================================
# 2. CLASSIFICATION, PROBABILITY & CALIBRATION EVALUATION (Accident Risk)
# ==============================================================================


def evaluate_calibration(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Brier score, calibration curve bins, and Expected Calibration Error (ECE)."""
    yt, yp = _validate_same_shape_1d(y_true, y_prob, "y_prob")
    if np.any(~np.isfinite(yt)) or np.any(~np.isfinite(yp)):
        raise EvaluationValidationError("y_true and y_prob must contain only finite values.")
    unique_cls = sorted(int(c) for c in np.unique(yt))
    if len(unique_cls) < 2:
        return {
            "brier_score": round(float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0), pos_label=1)), 6)
            if set(unique_cls).issubset({0, 1})
            else None,
            "ece": None,
            "prob_true": [],
            "prob_pred": [],
            "warning": "calibration_curve_undefined_for_single_class_target",
        }
    if not set(unique_cls).issubset({0, 1}):
        raise EvaluationValidationError("evaluate_calibration expects binary labels in {0, 1}.")

    yp_clip = np.clip(yp, 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp_clip))
    prob_true, prob_pred = calibration_curve(yt, yp_clip, n_bins=n_bins, strategy="uniform")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (yp_clip >= lo) & (yp_clip <= hi if idx == n_bins - 1 else yp_clip < hi)
        if np.any(in_bin):
            ece += (np.sum(in_bin) / len(yt)) * abs(float(np.mean(yt[in_bin])) - float(np.mean(yp_clip[in_bin])))

    return {
        "brier_score": round(brier, 6),
        "ece": round(float(ece), 6),
        "prob_true": [round(float(v), 6) for v in prob_true],
        "prob_pred": [round(float(v), 6) for v in prob_pred],
    }


def evaluate_threshold_sweep(
    y_true: Any,
    y_prob: Any,
    *,
    thresholds: Sequence[float] = (0.30, 0.40, 0.50, 0.60, 0.70),
) -> List[Dict[str, Any]]:
    """Compute threshold-dependent precision, recall, F1, and FPR for binary probabilities."""
    yt, yp = _validate_same_shape_1d(y_true, y_prob, "y_prob")
    yt_int = yt.astype(np.int64)
    rows: List[Dict[str, Any]] = []
    for th in thresholds:
        y_hat = (yp >= float(th)).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(yt_int, y_hat, labels=[0, 1]).ravel()
        neg = tn + fp
        rows.append(
            {
                "threshold": round(float(th), 4),
                "precision_pos": round(float(precision_score(yt_int, y_hat, zero_division=0)), 6),
                "recall_pos": round(float(recall_score(yt_int, y_hat, zero_division=0)), 6),
                "f1_pos": round(float(f1_score(yt_int, y_hat, zero_division=0)), 6),
                "fpr": round(float(fp / neg), 6) if neg > 0 else None,
                "predicted_positive_count": int(tp + fp),
            }
        )
    return rows


def evaluate_classification(
    y_true: Any,
    y_pred_class: Optional[Any] = None,
    *,
    y_prob: Optional[Any] = None,
    threshold: float = 0.50,
    labels: Optional[Sequence[int]] = None,
    model_name: str,
    model_version: str,
    dataset_reference: str,
    evaluation_split: str,
    target: str = "accident_risk_label",
) -> EvaluationRecord:
    """Compute sklearn binary or multiclass metrics, class-wise support, AUC, and calibration."""
    yt_raw = np.asarray(y_true)
    if yt_raw.ndim != 1 or yt_raw.size == 0:
        raise EvaluationValidationError("y_true must be a non-empty 1D label array.")
    if np.any(~np.isfinite(yt_raw)):
        raise EvaluationValidationError("y_true contains non-finite values.")
    yt = yt_raw.astype(np.int64)

    warnings: List[str] = []
    probs_arr: Optional[np.ndarray] = None
    if y_prob is not None:
        probs_arr = np.asarray(y_prob, dtype=np.float64)
        if np.any(~np.isfinite(probs_arr)):
            raise EvaluationValidationError("y_prob contains non-finite values.")
        if probs_arr.shape[0] != yt.shape[0]:
            raise EvaluationValidationError(
                f"y_prob length {probs_arr.shape[0]} != y_true length {yt.shape[0]}."
            )

    if y_pred_class is not None:
        yp_c_raw = np.asarray(y_pred_class)
        if yp_c_raw.shape != yt.shape:
            raise EvaluationValidationError(
                f"y_pred_class shape {yp_c_raw.shape} != y_true shape {yt.shape}."
            )
        y_hat = yp_c_raw.astype(np.int64)
    elif probs_arr is not None:
        if probs_arr.ndim == 1:
            y_hat = (probs_arr >= float(threshold)).astype(np.int64)
        elif probs_arr.ndim == 2:
            y_hat = np.argmax(probs_arr, axis=1).astype(np.int64)
        else:
            raise EvaluationValidationError(f"Unsupported y_prob ndim={probs_arr.ndim}.")
    else:
        raise EvaluationValidationError("Provide at least one of y_pred_class or y_prob.")

    present_classes = sorted(int(c) for c in np.unique(yt))
    all_labels = sorted(set(present_classes) | set(int(c) for c in np.unique(y_hat)))
    if labels is not None:
        all_labels = sorted(set(int(x) for x in labels))
    elif len(all_labels) == 1 and set(all_labels).issubset({0, 1}):
        all_labels = [0, 1]

    is_binary = len(all_labels) <= 2 and set(all_labels).issubset({0, 1})
    is_single_class = len(present_classes) < 2

    # Check class imbalance cleanly
    _, class_counts = np.unique(yt, return_counts=True)
    min_share = float(np.min(class_counts) / yt.size)
    if not is_single_class and min_share < 0.35:
        warnings.append(
            f"imbalanced_evaluation_split (minority_share={min_share:.4f}); do not rely on raw accuracy alone"
        )

    acc = float(accuracy_score(yt, y_hat))
    bal_acc = float(balanced_accuracy_score(yt, y_hat))
    cm = confusion_matrix(yt, y_hat, labels=all_labels)
    cls_report = classification_report(
        yt, y_hat, labels=all_labels, output_dict=True, zero_division=0
    )

    if is_binary:
        prec = float(precision_score(yt, y_hat, pos_label=1, zero_division=0))
        rec = float(recall_score(yt, y_hat, pos_label=1, zero_division=0))
        f1 = float(f1_score(yt, y_hat, pos_label=1, zero_division=0))
    else:
        prec = float(precision_score(yt, y_hat, average="macro", zero_division=0))
        rec = float(recall_score(yt, y_hat, average="macro", zero_division=0))
        f1 = float(f1_score(yt, y_hat, average="macro", zero_division=0))

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    brier: Optional[float] = None
    logloss_val: Optional[float] = None
    cal_diag: Optional[Dict[str, Any]] = None
    th_sweep: Optional[List[Dict[str, Any]]] = None

    if probs_arr is not None:
        if is_single_class:
            warnings.append("roc_auc_and_pr_auc_undefined_for_single_class_y_true")
        elif is_binary:
            p1 = probs_arr[:, 1] if (probs_arr.ndim == 2 and probs_arr.shape[1] >= 2) else probs_arr.reshape(-1)
            roc_auc = round(float(roc_auc_score(yt, p1)), 6)
            pr_auc = round(float(average_precision_score(yt, p1)), 6)
            brier = round(float(brier_score_loss(yt, np.clip(p1, 0.0, 1.0))), 6)
            logloss_val = round(float(log_loss(yt, np.clip(p1, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 6)
            cal_diag = evaluate_calibration(yt, p1)
            th_sweep = evaluate_threshold_sweep(yt, p1)
        elif probs_arr.ndim == 2 and probs_arr.shape[1] == len(all_labels) and len(present_classes) == len(all_labels):
            roc_auc = round(float(roc_auc_score(yt, probs_arr, multi_class="ovr", average="macro")), 6)
            # Macro OVR average precision for multiclass
            ap_scores = [
                float(average_precision_score((yt == c).astype(int), probs_arr[:, idx]))
                for idx, c in enumerate(all_labels)
            ]
            pr_auc = round(float(np.mean(ap_scores)), 6)
            logloss_val = round(float(log_loss(yt, np.clip(probs_arr, 1e-7, 1.0), labels=all_labels)), 6)
        else:
            warnings.append("probabilistic_auc_skipped_class_count_or_shape_unsupported")
    else:
        warnings.append("roc_auc_pr_auc_brier_skipped_no_probability_scores_provided")

    metrics_dict: Dict[str, Any] = {
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss_val,
        "threshold": round(float(threshold), 4) if is_binary else None,
        "confusion_matrix": cm.tolist(),
        "labels": all_labels,
        "classification_report": cls_report,
        "calibration_diagnostics": cal_diag,
        "threshold_sweep": th_sweep,
        "sample_count": int(yt.size),
    }

    return EvaluationRecord(
        model_name=model_name,
        model_version=model_version,
        task="accident_risk_classification",
        dataset_reference=dataset_reference,
        evaluation_split=evaluation_split,
        target=target,
        metrics=metrics_dict,
        warnings=tuple(warnings),
    )


# ==============================================================================
# 3. ANOMALY DETECTION EVALUATION (Unsupervised vs Synthetic Separately)
# ==============================================================================


def evaluate_anomaly_unsupervised(
    anomaly_scores: Any,
    *,
    selected_threshold: float,
    model_name: str,
    model_version: str,
    dataset_reference: str,
    evaluation_split: str,
    valid_mask: Optional[Any] = None,
    benign_mask: Optional[Any] = None,
    abrupt_drop_mask: Optional[Any] = None,
    threshold_grid: Optional[Sequence[float]] = None,
) -> EvaluationRecord:
    """Evaluate unlabeled anomaly detector outputs strictly without fabricating P/R/F1."""
    scores = _as_1d_float_array(anomaly_scores, "anomaly_scores")
    if float(selected_threshold) <= 0.0:
        raise EvaluationValidationError("selected_threshold must be > 0.0.")

    mask = np.isfinite(scores)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if vm.shape != scores.shape:
            raise EvaluationValidationError("valid_mask shape must match anomaly_scores.")
        mask &= vm

    if not np.any(mask):
        raise EvaluationValidationError("No valid finite anomaly scores remain for evaluation.")

    s_val = scores[mask]
    flagged = s_val >= float(selected_threshold)
    flag_rate_pct = float(np.mean(flagged) * 100.0)

    qs = np.percentile(s_val, [0, 50, 90, 95, 99, 100])
    dist = {
        "min": round(float(qs[0]), 6),
        "p50": round(float(qs[1]), 6),
        "p90": round(float(qs[2]), 6),
        "p95": round(float(qs[3]), 6),
        "p99": round(float(qs[4]), 6),
        "max": round(float(qs[5]), 6),
        "mean": round(float(np.mean(s_val)), 6),
        "std": round(float(np.std(s_val)), 6),
    }

    benign_fp_rate_pct: Optional[float] = None
    if benign_mask is not None:
        bm = np.asarray(benign_mask, dtype=bool).reshape(-1)[mask]
        if np.any(bm):
            benign_fp_rate_pct = round(float(np.mean(flagged[bm]) * 100.0), 6)

    abrupt_det_rate_pct: Optional[float] = None
    if abrupt_drop_mask is not None:
        am = np.asarray(abrupt_drop_mask, dtype=bool).reshape(-1)[mask]
        if np.any(am):
            abrupt_det_rate_pct = round(float(np.mean(flagged[am]) * 100.0), 6)

    grid_vals = list(threshold_grid) if threshold_grid else [
        round(float(np.percentile(s_val, q)), 6) for q in (95, 97.5, 99, 99.5)
    ]
    th_rates = [
        {"threshold": th, "flag_rate_pct": round(float(np.mean(s_val >= th) * 100.0), 4)}
        for th in grid_vals
    ]

    metrics_dict: Dict[str, Any] = {
        "labelled_metrics_available": False,
        "selected_threshold": round(float(selected_threshold), 6),
        "evaluated_count": int(s_val.size),
        "excluded_or_outage_count": int((~mask).sum()),
        "flagged_count": int(np.sum(flagged)),
        "detection_flag_rate_pct": round(flag_rate_pct, 6),
        "benign_false_positive_rate_pct": benign_fp_rate_pct,
        "abrupt_drop_flag_rate_pct": abrupt_det_rate_pct,
        "score_distribution": dist,
        "threshold_sensitivity": th_rates,
    }

    return EvaluationRecord(
        model_name=model_name,
        model_version=model_version,
        task="anomaly_detection_unsupervised",
        dataset_reference=dataset_reference,
        evaluation_split=evaluation_split,
        target="unlabeled_traffic_anomaly_score",
        metrics=metrics_dict,
        warnings=(
            "no_ground_truth_labels_unsupervised_evaluation_only",
            "supervised_accuracy_precision_recall_f1_intentionally_omitted",
        ),
    )


def evaluate_anomaly_synthetic_or_labeled(
    y_true_anomaly: Any,
    anomaly_scores: Any,
    *,
    selected_threshold: float,
    model_name: str,
    model_version: str,
    dataset_reference: str,
    evaluation_split: str,
    label_source: str = "controlled_synthetic_perturbation",
) -> EvaluationRecord:
    """Compute P/R/F1/ROC-AUC/PR-AUC strictly on explicitly labeled or synthetic benchmarks."""
    if label_source not in ("controlled_synthetic_perturbation", "verified_incident_labels"):
        raise UnsupportedEvaluationError(
            f"Invalid label_source '{label_source}'. Unlabeled data must use evaluate_anomaly_unsupervised()."
        )
    yt, sc = _validate_same_shape_1d(y_true_anomaly, anomaly_scores, "anomaly_scores")
    yt_int = yt.astype(np.int64)
    y_hat = (sc >= float(selected_threshold)).astype(np.int64)

    has_both = len(np.unique(yt_int)) == 2
    cm = confusion_matrix(yt_int, y_hat, labels=[0, 1]).tolist()
    rep = classification_report(yt_int, y_hat, labels=[0, 1], output_dict=True, zero_division=0)

    metrics_dict: Dict[str, Any] = {
        "label_source": label_source,
        "selected_threshold": round(float(selected_threshold), 6),
        "precision": round(float(precision_score(yt_int, y_hat, zero_division=0)), 6),
        "recall": round(float(recall_score(yt_int, y_hat, zero_division=0)), 6),
        "f1_score": round(float(f1_score(yt_int, y_hat, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(yt_int, sc)), 6) if has_both else None,
        "pr_auc": round(float(average_precision_score(yt_int, sc)), 6) if has_both else None,
        "confusion_matrix": cm,
        "classification_report": rep,
        "sample_count": int(yt_int.size),
    }

    warns = (
        ("synthetic_perturbation_benchmark_not_real_world_incident_accuracy",)
        if label_source == "controlled_synthetic_perturbation"
        else ()
    )

    return EvaluationRecord(
        model_name=model_name,
        model_version=model_version,
        task="anomaly_detection_synthetic_benchmark",
        dataset_reference=dataset_reference,
        evaluation_split=evaluation_split,
        target=label_source,
        metrics=metrics_dict,
        warnings=warns,
    )


# ==============================================================================
# 4. CROSS-MODEL COMPARISON
# ==============================================================================


def compare_evaluation_records(records: Sequence[EvaluationRecord]) -> Dict[str, Any]:
    """Compare models cleanly within matching task families without crossing metrics."""
    if not records:
        raise EvaluationValidationError("records cannot be empty for comparison.")

    by_task: Dict[str, List[EvaluationRecord]] = {}
    for rec in records:
        by_task.setdefault(rec.task, []).append(rec)

    comparisons: Dict[str, Any] = {}
    for task_name, group in by_task.items():
        if task_name == "traffic_forecasting_regression":
            # Rank within each (dataset, horizon) by lowest RMSE then MAE
            buckets: Dict[str, List[EvaluationRecord]] = {}
            for r in group:
                key = f"{r.dataset_reference}__{r.horizon_minutes or 'all'}min"
                buckets.setdefault(key, []).append(r)
            comparisons[task_name] = {
                bkey: [
                    {"model_name": x.model_name, "mae": x.metrics["mae"], "rmse": x.metrics["rmse"], "r2": x.metrics["r2"]}
                    for x in sorted(items, key=lambda rec: (rec.metrics["rmse"], rec.metrics["mae"]))
                ]
                for bkey, items in buckets.items()
            }
        elif task_name == "accident_risk_classification":
            ranked = sorted(
                group,
                key=lambda rec: (
                    rec.metrics.get("roc_auc") if rec.metrics.get("roc_auc") is not None else -1.0,
                    rec.metrics.get("pr_auc") if rec.metrics.get("pr_auc") is not None else -1.0,
                ),
                reverse=True,
            )
            comparisons[task_name] = [
                {
                    "model_name": x.model_name,
                    "roc_auc": x.metrics.get("roc_auc"),
                    "pr_auc": x.metrics.get("pr_auc"),
                    "balanced_accuracy": x.metrics.get("balanced_accuracy"),
                    "f1_score": x.metrics.get("f1_score"),
                }
                for x in ranked
            ]
        else:
            comparisons[task_name] = [x.to_flat_row() for x in group]

    return {
        "total_records": len(records),
        "tasks_compared": sorted(by_task.keys()),
        "rankings": comparisons,
    }
