"""Report serialization (JSON, CSV, Markdown) and Matplotlib plotting helpers."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .metrics import evaluate_calibration
from .schemas import DEFAULT_EVALUATION_REPORTS_DIR, EvaluationRecord, EvaluationValidationError, utc_now_iso


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_actual_vs_predicted(
    y_true: Any,
    y_pred: Any,
    out_path: Path,
    *,
    title: str = "Actual vs Predicted Speed",
    unit: str = "mph",
    max_points: int = 5000,
) -> Path:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size > max_points:
        idx = np.linspace(0, yt.size - 1, num=max_points, dtype=int)
        yt, yp = yt[idx], yp[idx]

    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.scatter(yt, yp, alpha=0.35, s=12, color="#2563eb", edgecolors="none")
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#dc2626", linewidth=1.4, label="Ideal (y=x)")
    ax.set_xlabel(f"Actual ({unit})")
    ax.set_ylabel(f"Predicted ({unit})")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def plot_residual_distribution(
    y_true: Any,
    y_pred: Any,
    out_path: Path,
    *,
    title: str = "Prediction Residual Distribution (Predicted - Actual)",
    unit: str = "mph",
) -> Path:
    res = np.asarray(y_pred, dtype=np.float64).reshape(-1) - np.asarray(y_true, dtype=np.float64).reshape(-1)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.hist(res, bins=40, density=True, alpha=0.75, color="#0d9488", edgecolor="#1e293b", linewidth=0.3)
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Zero Error")
    ax.set_xlabel(f"Residual ({unit})")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def plot_confusion_matrix(
    cm: Any,
    labels: Sequence[Any],
    out_path: Path,
    *,
    title: str = "Confusion Matrix",
) -> Path:
    cm_arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_arr, display_labels=list(labels))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    return _save_fig(fig, out_path)


def plot_roc_curve(
    y_true: Any,
    y_prob: Any,
    out_path: Path,
    *,
    model_name: str = "Model",
    title: str = "ROC Curve",
) -> Path:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(np.unique(yt)) < 2:
        raise EvaluationValidationError("Cannot plot ROC curve with a single class in y_true.")
    fpr, tpr, _ = roc_curve(yt, yp)
    auc_val = float(roc_auc_score(yt, yp))
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot(fpr, tpr, color="#2563eb", linewidth=2.0, label=f"{model_name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def plot_pr_curve(
    y_true: Any,
    y_prob: Any,
    out_path: Path,
    *,
    model_name: str = "Model",
    title: str = "Precision-Recall Curve",
) -> Path:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(np.unique(yt)) < 2:
        raise EvaluationValidationError("Cannot plot PR curve with a single class in y_true.")
    prec, rec, _ = precision_recall_curve(yt, yp)
    ap = float(average_precision_score(yt, yp))
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot(rec, prec, color="#7c3aed", linewidth=2.0, label=f"{model_name} (AP = {ap:.4f})")
    ax.axhline(float(np.mean(yt)), linestyle="--", color="#64748b", label=f"Prevalence = {np.mean(yt):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def plot_calibration_curve(
    y_true: Any,
    y_prob: Any,
    out_path: Path,
    *,
    model_name: str = "Model",
    n_bins: int = 10,
    title: str = "Probability Calibration Curve",
) -> Path:
    cal = evaluate_calibration(y_true, y_prob, n_bins=n_bins)
    if not cal["prob_pred"]:
        raise EvaluationValidationError("Cannot plot calibration curve on single-class target.")
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot(cal["prob_pred"], cal["prob_true"], marker="o", linewidth=2.0, color="#ea580c", label=f"{model_name} (Brier={cal['brier_score']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def plot_anomaly_score_distribution(
    anomaly_scores: Any,
    threshold: float,
    out_path: Path,
    *,
    title: str = "Anomaly Score Distribution",
    clip_percentile: float = 99.8,
) -> Path:
    sc = np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
    sc = sc[np.isfinite(sc)]
    if sc.size == 0:
        raise EvaluationValidationError("No finite anomaly scores to plot.")
    hi = float(np.percentile(sc, clip_percentile))
    clipped = sc[sc <= hi]
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.hist(clipped, bins=40, density=True, alpha=0.78, color="#2563eb", edgecolor="#1e293b", linewidth=0.3)
    ax.axvline(float(threshold), color="#dc2626", linestyle="--", linewidth=1.6, label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    return _save_fig(fig, out_path)


def serialize_evaluation_reports(
    records: Sequence[EvaluationRecord],
    comparison: Optional[Dict[str, Any]] = None,
    out_dir: Path = DEFAULT_EVALUATION_REPORTS_DIR,
    prefix: str = "unified_evaluation",
) -> Dict[str, str]:
    """Export evaluation records to machine-readable JSON, flat CSV, and readable Markdown."""
    if not records:
        raise EvaluationValidationError("records cannot be empty when exporting reports.")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at_utc": utc_now_iso(),
        "total_records": len(records),
        "comparison": comparison or {},
        "records": [r.to_dict() for r in records],
    }

    json_path = target_dir / f"{prefix}.json"
    csv_path = target_dir / f"{prefix}.csv"
    md_path = target_dir / f"{prefix}.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    flat_rows = [r.to_flat_row() for r in records]
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    lines: List[str] = [
        "# ROADGUARD — Unified ML Evaluation Report",
        "",
        f"Generated At (UTC): `{payload['generated_at_utc']}` | Total Evaluations: `{len(records)}`",
        "",
        "| Task | Dataset | Split | Horizon | Model | Version | Key Metrics | Warnings |",
        "|---|---|---|---:|---|---|---|---:|",
    ]
    for r in records:
        m = r.metrics
        if r.task == "traffic_forecasting_regression":
            summary = f"MAE={m.get('mae')}, RMSE={m.get('rmse')}, R2={m.get('r2')}"
        elif r.task == "accident_risk_classification":
            summary = f"ROC-AUC={m.get('roc_auc')}, PR-AUC={m.get('pr_auc')}, F1={m.get('f1_score')}, Brier={m.get('brier_score')}"
        else:
            summary = f"FlagRate={m.get('detection_flag_rate_pct')}% (th={m.get('selected_threshold')})"
        h_str = f"{r.horizon_minutes}m" if r.horizon_minutes is not None else "—"
        lines.append(
            f"| `{r.task}` | `{r.dataset_reference}` | `{r.evaluation_split}` | {h_str} | "
            f"`{r.model_name}` | `{r.model_version}` | {summary} | {len(r.warnings)} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
    }
