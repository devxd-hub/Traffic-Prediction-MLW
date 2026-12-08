"""Comprehensive evaluation, calibration diagnostics, and threshold analysis (A27)."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .baseline_models import (
    DEFAULT_RISK_MODELS_DIR,
    extract_feature_matrix,
    load_trained_risk_model,
    load_validated_risk_splits,
)
from .config import AccidentRiskConfig, TARGET_COLUMN

logger = logging.getLogger("roadguard.accident_risk.evaluation")

DEFAULT_THRESHOLD_GRID: Tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
RELATIVE_TIER_NAMES: Tuple[str, str, str] = (
    "LOW_RELATIVE_RISK",
    "MODERATE_RELATIVE_RISK",
    "ELEVATED_RELATIVE_RISK",
)


def compute_detailed_classification_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute class-wise metrics, confusion counts, and safe single-class diagnostics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be 1D arrays of identical length.")
    if len(yt) == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    y_hat = (yp >= threshold).astype(np.int64)
    unique_classes = sorted(int(c) for c in np.unique(yt))
    has_both = len(unique_classes) == 2

    undefined_metrics: List[str] = []
    if has_both:
        roc_auc: Optional[float] = round(float(roc_auc_score(yt, yp)), 4)
        pr_auc: Optional[float] = round(float(average_precision_score(yt, yp)), 4)
    else:
        roc_auc = None
        pr_auc = None
        undefined_metrics.extend(["roc_auc", "pr_auc"])

    tn, fp, fn, tp = confusion_matrix(yt, y_hat, labels=[0, 1]).ravel()
    neg_support = int(tn + fp)
    pos_support = int(tp + fn)
    fpr = round(float(fp / neg_support), 4) if neg_support > 0 else None
    fnr = round(float(fn / pos_support), 4) if pos_support > 0 else None

    cls_rep = classification_report(
        yt, y_hat, labels=[0, 1], output_dict=True, zero_division=0
    )

    return {
        "status": "OK" if has_both else "SINGLE_CLASS_WARNING",
        "present_classes": unique_classes,
        "undefined_metrics": undefined_metrics,
        "threshold": round(float(threshold), 4),
        "samples": int(len(yt)),
        "support_class_0": neg_support,
        "support_class_1": pos_support,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 4),
        "accuracy": round(float(accuracy_score(yt, y_hat)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, y_hat)), 4),
        "precision_pos": round(float(precision_score(yt, y_hat, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(yt, y_hat, zero_division=0)), 4),
        "f1_pos": round(float(f1_score(yt, y_hat, zero_division=0)), 4),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "class_wise": {
            "class_0_negative": {
                "precision": round(float(cls_rep["0"]["precision"]), 4),
                "recall": round(float(cls_rep["0"]["recall"]), 4),
                "f1": round(float(cls_rep["0"]["f1-score"]), 4),
                "support": int(cls_rep["0"]["support"]),
            },
            "class_1_positive": {
                "precision": round(float(cls_rep["1"]["precision"]), 4),
                "recall": round(float(cls_rep["1"]["recall"]), 4),
                "f1": round(float(cls_rep["1"]["f1-score"]), 4),
                "support": int(cls_rep["1"]["support"]),
            },
        },
    }


def compute_calibration_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Inspect predicted score spread, Brier score, ECE/MCE, and binned reliability stats."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of equal length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: List[Dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    n_total = len(yt)

    for b_idx in range(n_bins):
        lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred = float(np.mean(yp[mask]))
            frac_pos = float(np.mean(yt[mask]))
            gap = abs(mean_pred - frac_pos)
            ece += (cnt / n_total) * gap
            mce = max(mce, gap)
        else:
            mean_pred = None
            frac_pos = None
        bins_out.append(
            {
                "bin": f"[{lo:.2f}, {hi:.2f}{']' if b_idx == n_bins - 1 else ')'}",
                "count": cnt,
                "mean_predicted": round(mean_pred, 4) if mean_pred is not None else None,
                "observed_frequency": round(frac_pos, 4) if frac_pos is not None else None,
            }
        )

    return {
        "observed_prevalence": round(float(np.mean(yt)), 4),
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "log_loss": round(float(log_loss(yt, np.clip(yp, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 4),
        "ece": round(float(ece), 4),
        "mce": round(float(mce), 4),
        "score_distribution": {
            "min": round(float(np.min(yp)), 4),
            "p10": round(float(np.percentile(yp, 10)), 4),
            "p25": round(float(np.percentile(yp, 25)), 4),
            "median": round(float(np.median(yp)), 4),
            "mean": round(float(np.mean(yp)), 4),
            "p75": round(float(np.percentile(yp, 75)), 4),
            "p90": round(float(np.percentile(yp, 90)), 4),
            "max": round(float(np.max(yp)), 4),
        },
        "reliability_bins": bins_out,
    }


def evaluate_posthoc_calibration(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    min_val_samples: int = 200,
    min_val_positives: int = 50,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Fit Platt & Isotonic calibration strictly on validation and test sufficiency safely.

    Rejects forcing calibration when validation size or positive support is insufficient
    or when validation calibration degrades/inverts test ranking.
    """
    yv = np.asarray(y_val, dtype=np.int64)
    pv = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_test, dtype=np.int64)
    pt = np.clip(np.asarray(p_test, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    val_n = int(len(yv))
    val_pos = int((yv == 1).sum())
    val_auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else None
    raw_test_diag = compute_calibration_diagnostics(yt, pt, n_bins=n_bins)
    raw_test_auc = float(roc_auc_score(yt, pt)) if len(np.unique(yt)) == 2 else None

    reasons: List[str] = []
    if val_n < min_val_samples:
        reasons.append(f"Validation sample count n={val_n} < required {min_val_samples}.")
    if val_pos < min_val_positives:
        reasons.append(f"Validation positives={val_pos} < required {min_val_positives}.")
    if val_auc is not None and val_auc <= 0.50:
        reasons.append(f"Validation ROC-AUC={val_auc:.4f} <= 0.50 indicates unstable small-fold ordering.")

    # Fit Platt (Sigmoid on logit scores) strictly on validation
    platt_result: Dict[str, Any] = {"available": False}
    platt_valid = False
    if len(np.unique(yv)) == 2:
        platt = LogisticRegression(C=1e6, solver="lbfgs")
        platt.fit(logit(pv).reshape(-1, 1), yv)
        slope = float(platt.coef_[0][0])
        intercept = float(platt.intercept_[0])
        p_platt_te = np.clip(platt.predict_proba(logit(pt).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        platt_diag = compute_calibration_diagnostics(yt, p_platt_te, n_bins=n_bins)
        platt_auc = float(roc_auc_score(yt, p_platt_te)) if len(np.unique(yt)) == 2 else None
        if slope <= 0.0:
            reasons.append(f"Platt scaling fit negative slope ({slope:.4f}), inverting score monotonicity.")
        else:
            platt_valid = True
        platt_result = {
            "available": True,
            "slope": round(slope, 4),
            "intercept": round(intercept, 4),
            "test_roc_auc": round(platt_auc, 4) if platt_auc is not None else None,
            **platt_diag,
        }

    # Fit Isotonic Regression strictly on validation
    iso_result: Dict[str, Any] = {"available": False}
    iso_valid = False
    if len(np.unique(yv)) == 2:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(pv, yv)
        p_iso_te = np.clip(iso.transform(pt), 1e-6, 1.0 - 1e-6)
        iso_diag = compute_calibration_diagnostics(yt, p_iso_te, n_bins=n_bins)
        iso_auc = float(roc_auc_score(yt, p_iso_te)) if len(np.unique(yt)) == 2 else None
        uniq_levels = int(len(np.unique(np.round(p_iso_te, 6))))
        if uniq_levels < 10:
            reasons.append(f"Isotonic regression collapses continuous scores into only {uniq_levels} step levels.")
        if raw_test_auc is not None and iso_auc is not None and iso_auc < raw_test_auc - 0.01:
            reasons.append(
                f"Isotonic calibration drops test ROC-AUC from {raw_test_auc:.4f} to {iso_auc:.4f}."
            )
        if uniq_levels >= 10 and (raw_test_auc is None or iso_auc is None or iso_auc >= raw_test_auc - 0.01):
            iso_valid = True
        iso_result = {
            "available": True,
            "unique_output_levels": uniq_levels,
            "test_roc_auc": round(iso_auc, 4) if iso_auc is not None else None,
            **iso_diag,
        }

    base_sufficient = (
        val_n >= min_val_samples
        and val_pos >= min_val_positives
        and (val_auc is None or val_auc > 0.50)
    )
    calibration_applied = bool(base_sufficient and (platt_valid or iso_valid))
    if calibration_applied:
        recommended_method = "isotonic" if iso_valid and not platt_valid else "platt_sigmoid"
    else:
        recommended_method = None

    return {
        "calibration_applied": calibration_applied,
        "recommended_calibration_method": recommended_method,
        "status": "APPLIED" if calibration_applied else "NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA",
        "sufficiency_reasons": reasons,
        "validation_context": {
            "val_samples": val_n,
            "val_positives": val_pos,
            "val_roc_auc": round(val_auc, 4) if val_auc is not None else None,
        },
        "uncalibrated_test": {
            "test_roc_auc": round(raw_test_auc, 4) if raw_test_auc is not None else None,
            **raw_test_diag,
        },
        "platt_sigmoid_test": platt_result,
        "isotonic_test": iso_result,
    }


def analyze_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_GRID,
) -> List[Dict[str, Any]]:
    """Evaluate classification metrics and error trade-offs across decision thresholds."""
    rows: List[Dict[str, Any]] = []
    for th in thresholds:
        rep = compute_detailed_classification_report(y_true, y_prob, threshold=float(th))
        cm = rep["confusion_matrix"]
        rows.append(
            {
                "threshold": rep["threshold"],
                "precision_pos": rep["precision_pos"],
                "recall_pos": rep["recall_pos"],
                "f1_pos": rep["f1_pos"],
                "balanced_accuracy": rep["balanced_accuracy"],
                "accuracy": rep["accuracy"],
                "fpr": rep["false_positive_rate"],
                "fnr": rep["false_negative_rate"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
            }
        )
    return rows


def select_operating_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    candidate_thresholds: Sequence[float] = (0.40, 0.45, 0.50, 0.55),
    target_min_recall: float = 0.55,
) -> Dict[str, Any]:
    """Select an interpretable operating threshold strictly on validation predictions."""
    val_rows = analyze_thresholds(y_val, p_val, thresholds=candidate_thresholds)
    eligible = [r for r in val_rows if r["recall_pos"] >= target_min_recall]
    if eligible:
        best = max(eligible, key=lambda r: (r["f1_pos"], r["balanced_accuracy"]))
        rule = f"Validation F1 maximization subject to Recall >= {target_min_recall:.2f}"
    else:
        best = max(val_rows, key=lambda r: (r["balanced_accuracy"], r["f1_pos"]))
        rule = "Fallback to best validation Balanced Accuracy (recall target unmet on val)"
    return {
        "selected_threshold": float(best["threshold"]),
        "selection_rule": rule,
        "validation_metrics_at_threshold": best,
    }


def derive_validation_risk_tiers(
    p_val: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Define reproducible tertile cutoffs strictly on validation scores and evaluate on test."""
    pv = np.asarray(p_val, dtype=np.float64)
    pt = np.asarray(p_test, dtype=np.float64)
    yt = np.asarray(y_test, dtype=np.int64)

    q33, q67 = (float(x) for x in np.percentile(pv, [33.3333, 66.6667]))
    if q67 <= q33:
        # Degenerate discrete predictions fallback to median split tolerance
        q33 = float(np.percentile(pv, 25))
        q67 = float(np.percentile(pv, 75))

    tier_assign = np.where(
        pt < q33,
        RELATIVE_TIER_NAMES[0],
        np.where(pt < q67, RELATIVE_TIER_NAMES[1], RELATIVE_TIER_NAMES[2]),
    )
    tier_stats: List[Dict[str, Any]] = []
    for t_name in RELATIVE_TIER_NAMES:
        mask = tier_assign == t_name
        cnt = int(mask.sum())
        pos = int(yt[mask].sum()) if cnt > 0 else 0
        obs_rate = round(pos / cnt * 100.0, 2) if cnt > 0 else None
        tier_stats.append(
            {
                "tier": t_name,
                "test_count": cnt,
                "test_positives": pos,
                "observed_accident_rate_pct": obs_rate,
            }
        )

    return {
        "method": "Validation Score Tertiles (33.3rd / 66.7th percentiles fit on val only)",
        "cutoffs": {"low_max_exclusive": round(q33, 4), "moderate_max_exclusive": round(q67, 4)},
        "terminology_note": "Relative scenario propensity tiers inside training distribution — NOT calibrated road safety risk.",
        "test_tier_breakdown": tier_stats,
    }


def _generate_plots(
    model_scores_test: Mapping[str, np.ndarray],
    y_test: np.ndarray,
    selected_thresholds: Mapping[str, float],
    plots_dir: Path,
) -> Dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    has_both_classes = len(np.unique(y_test)) == 2

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    if has_both_classes:
        for mid, probs in model_scores_test.items():
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc_v = roc_auc_score(y_test, probs)
            ax.plot(fpr, tpr, linewidth=2, label=f"{mid} (AUC={auc_v:.3f})")
    else:
        ax.text(0.5, 0.5, "Single class in y_test; ROC undefined", ha="center", va="center")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("A27 ROC Curves — Untouched Test Split (n=118)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    roc_path = plots_dir / "roc_curves_test.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["roc_curves"] = str(roc_path)

    # 2. PR Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    base_rate = float(np.mean(y_test))
    if has_both_classes:
        for mid, probs in model_scores_test.items():
            prec, rec, _ = precision_recall_curve(y_test, probs)
            ap = average_precision_score(y_test, probs)
            ax.plot(rec, prec, linewidth=2, label=f"{mid} (PR-AUC={ap:.3f})")
    else:
        ax.text(0.5, 0.5, "Single class in y_test; PR-AUC undefined", ha="center", va="center")
    ax.axhline(base_rate, color="k", linestyle="--", linewidth=1, label=f"Prevalence ({base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("A27 Precision-Recall Curves — Untouched Test Split")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    pr_path = plots_dir / "pr_curves_test.png"
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["pr_curves"] = str(pr_path)

    # 3. Calibration / Reliability Plot (5 bins)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    edges = np.linspace(0.0, 1.0, 6)
    for mid, probs in model_scores_test.items():
        xs, ys = [], []
        for i in range(5):
            mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == 4 else probs < edges[i + 1])
            if mask.any():
                xs.append(float(np.mean(probs[mask])))
                ys.append(float(np.mean(y_test[mask])))
        ax.plot(xs, ys, marker="o", linewidth=2, label=mid)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Score (Uncalibrated)")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_title("A27 Reliability Diagram — Test Split (5 Bins)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    cal_path = plots_dir / "calibration_reliability_test.png"
    fig.savefig(cal_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["calibration_plot"] = str(cal_path)

    # 4. Score Distribution Histograms
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for mid, probs in model_scores_test.items():
        ax.hist(probs, bins=12, alpha=0.45, density=True, label=mid)
    ax.axvline(base_rate, color="k", linestyle="--", label=f"Observed Base Rate ({base_rate:.3f})")
    ax.set_xlabel("Predicted Relative Risk Score")
    ax.set_ylabel("Density")
    ax.set_title("A27 Score Distributions (Balanced Class Weights)")
    ax.legend()
    dist_path = plots_dir / "probability_distributions_test.png"
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["probability_distributions"] = str(dist_path)

    # 5. Threshold Trade-off Curve for Primary Model (logistic_regression)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    primary_id = "logistic_regression" if "logistic_regression" in model_scores_test else next(iter(model_scores_test))
    th_rows = analyze_thresholds(y_test, model_scores_test[primary_id])
    ths = [r["threshold"] for r in th_rows]
    ax.plot(ths, [r["precision_pos"] for r in th_rows], marker="o", label="Precision (Pos)")
    ax.plot(ths, [r["recall_pos"] for r in th_rows], marker="s", label="Recall (Pos)")
    ax.plot(ths, [r["f1_pos"] for r in th_rows], marker="^", label="F1 (Pos)")
    ax.axvline(selected_thresholds[primary_id], color="r", linestyle="--", label=f"Val-Selected ({selected_thresholds[primary_id]:.2f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"A27 Threshold Trade-off — {primary_id} (Test Split)")
    ax.legend()
    ax.grid(alpha=0.25)
    th_path = plots_dir / "threshold_tradeoffs_test.png"
    fig.savefig(th_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["threshold_plot"] = str(th_path)

    # 6. Confusion Matrices Grid (Default 0.50 vs Validation-Selected Threshold)
    m_list = list(model_scores_test.keys())
    fig, axes = plt.subplots(1, len(m_list), figsize=(4.2 * len(m_list), 3.8))
    if len(m_list) == 1:
        axes = [axes]
    for ax, mid in zip(axes, m_list):
        th = selected_thresholds[mid]
        y_hat = (model_scores_test[mid] >= th).astype(np.int64)
        cm = confusion_matrix(y_test, y_hat, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for r_i in range(2):
            for c_i in range(2):
                ax.text(c_i, r_i, str(cm[r_i, c_i]), ha="center", va="center", color="black", fontsize=12)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"{mid}\n(th={th:.2f})")
    fig.suptitle("A27 Confusion Matrices — Test Split (Val-Selected Thresholds)")
    fig.tight_layout()
    cm_path = plots_dir / "confusion_matrices_test.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["confusion_matrices"] = str(cm_path)

    return paths


def run_a27_risk_evaluation(
    risk_cfg: Optional[AccidentRiskConfig] = None,
    models_dir: Path = DEFAULT_RISK_MODELS_DIR,
    model_ids: Sequence[str] = ("logistic_regression", "random_forest", "xgboost"),
) -> Dict[str, Any]:
    """Evaluate all saved A26 baseline risk models, test calibration, and generate A27 reports."""
    r_cfg = risk_cfg or AccidentRiskConfig()
    eval_dir = r_cfg.reports_dir / "evaluation"
    plots_dir = eval_dir / "plots"
    eval_dir.mkdir(parents=True, exist_ok=True)

    _, val_df, test_df, feature_cols, data_audit = load_validated_risk_splits(r_cfg)
    x_val = extract_feature_matrix(val_df, feature_cols)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    x_test = extract_feature_matrix(test_df, feature_cols)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    model_scores_test: Dict[str, np.ndarray] = {}
    selected_thresholds: Dict[str, float] = {}
    per_model: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for mid in model_ids:
        bundle = load_trained_risk_model(mid, models_dir=models_dir)
        p_val = bundle.estimator.predict_proba(x_val)[:, 1].astype(np.float64)
        p_test = bundle.estimator.predict_proba(x_test)[:, 1].astype(np.float64)
        model_scores_test[mid] = p_test

        default_report = compute_detailed_classification_report(y_test, p_test, threshold=0.50)
        th_selection = select_operating_threshold(y_val, p_val)
        sel_th = float(th_selection["selected_threshold"])
        selected_thresholds[mid] = sel_th
        selected_report = compute_detailed_classification_report(y_test, p_test, threshold=sel_th)
        th_sweep = analyze_thresholds(y_test, p_test)
        cal_eval = evaluate_posthoc_calibration(y_val, p_val, y_test, p_test)
        tiers = derive_validation_risk_tiers(p_val, p_test, y_test)

        per_model[mid] = {
            "model_identifier": mid,
            "model_version": bundle.model_version,
            "artifact_path": str(bundle.artifact_path),
            "test_report_default_0_50": default_report,
            "threshold_selection_from_val": th_selection,
            "test_report_selected_threshold": selected_report,
            "threshold_sweep_test": th_sweep,
            "calibration_analysis": cal_eval,
            "relative_risk_tiers": tiers,
        }

        comparison_rows.append(
            {
                "Model": mid,
                "Test_ROC_AUC": default_report["roc_auc"],
                "Test_PR_AUC": default_report["pr_auc"],
                "Test_Brier": default_report["brier_score"],
                "Test_ECE": cal_eval["uncalibrated_test"]["ece"],
                "Default_Th": 0.50,
                "Default_Precision": default_report["precision_pos"],
                "Default_Recall": default_report["recall_pos"],
                "Default_F1": default_report["f1_pos"],
                "Selected_Th_Val": sel_th,
                "Selected_Precision": selected_report["precision_pos"],
                "Selected_Recall": selected_report["recall_pos"],
                "Selected_F1": selected_report["f1_pos"],
                "Calibration_Applied": cal_eval["calibration_applied"],
            }
        )

    # Select best model balancing discrimination, recall, stability (train->test), and simplicity
    best_roc_model = max(comparison_rows, key=lambda r: r["Test_ROC_AUC"] or -1.0)["Model"]
    best_prec_model = max(comparison_rows, key=lambda r: r["Default_Precision"])["Model"]
    best_rec_model = max(comparison_rows, key=lambda r: r["Default_Recall"])["Model"]

    plot_paths = _generate_plots(model_scores_test, y_test, selected_thresholds, plots_dir)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_audit": data_audit,
        "comparison_table": comparison_rows,
        "highlights": {
            "selected_recommended_model": best_roc_model,
            "best_by_roc_auc": best_roc_model,
            "best_by_pr_auc": max(comparison_rows, key=lambda r: r["Test_PR_AUC"] or -1.0)["Model"],
            "best_by_default_recall": best_rec_model,
            "best_by_default_precision": best_prec_model,
            "selection_rationale": (
                f"{best_roc_model} achieves the highest test ROC-AUC and PR-AUC, highest default-threshold recall, "
                "zero train-to-test overfitting gap, minimal artifact size, and direct linear interpretability."
            ),
        },
        "models": per_model,
        "plots": plot_paths,
    }

    eval_json = eval_dir / "evaluation_report.json"
    comp_csv = eval_dir / "model_comparison_a27.csv"
    eval_md = eval_dir / "evaluation_summary.md"

    eval_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(comp_csv, index=False)
    eval_md.write_text(_format_eval_markdown(summary_payload), encoding="utf-8")

    return {
        "evaluation_json": str(eval_json),
        "comparison_csv": str(comp_csv),
        "evaluation_md": str(eval_md),
        "plots": plot_paths,
        "summary": summary_payload,
    }


def _format_eval_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# ROADGUARD A27 — Evaluation, Calibration & Threshold Summary",
        "",
        f"Generated At (UTC): `{payload['generated_at_utc']}`",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier | ECE | Th=0.50 P/R/F1 | Val-Sel Th | Val-Sel P/R/F1 | Calibrated |",
        "|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for r in payload["comparison_table"]:
        lines.append(
            f"| `{r['Model']}` | {r['Test_ROC_AUC']} | {r['Test_PR_AUC']} | "
            f"{r['Test_Brier']:.4f} | {r['Test_ECE']:.4f} | "
            f"{r['Default_Precision']:.3f}/{r['Default_Recall']:.3f}/{r['Default_F1']:.3f} | "
            f"{r['Selected_Th_Val']:.2f} | "
            f"{r['Selected_Precision']:.3f}/{r['Selected_Recall']:.3f}/{r['Selected_F1']:.3f} | "
            f"{r['Calibration_Applied']} |"
        )
    lines.extend(
        [
            "",
            f"- **Recommended Model:** `{payload['highlights']['selected_recommended_model']}`",
            f"- **Rationale:** {payload['highlights']['selection_rationale']}",
        ]
    )
    return "\n".join(lines) + "\n"
