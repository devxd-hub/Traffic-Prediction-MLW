"""Deterministic tests for ROADGUARD's Unified ML Evaluation Framework."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.evaluation import (  # noqa: E402
    EvaluationValidationError,
    UnsupportedEvaluationError,
    compare_evaluation_records,
    evaluate_anomaly_synthetic_or_labeled,
    evaluate_anomaly_unsupervised,
    evaluate_calibration,
    evaluate_classification,
    evaluate_multi_horizon_regression,
    evaluate_regression,
    plot_actual_vs_predicted,
    plot_anomaly_score_distribution,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_pr_curve,
    plot_residual_distribution,
    plot_roc_curve,
    serialize_evaluation_reports,
)


def test_regression_metrics_multi_horizon_and_baseline_comparison() -> None:
    """Verify exact regression metrics, baseline comparison deltas, and per-horizon outputs."""
    yt = np.array([50.0, 60.0, 55.0, 40.0])
    yp = np.array([51.0, 58.0, 55.0, 42.0])
    yb = np.array([54.0, 55.0, 52.0, 45.0])

    recs = evaluate_multi_horizon_regression(
        {15: (yt, yp), 60: (yt, yb)},
        model_name="XGBoost",
        model_version="xgb-v1",
        dataset_reference="metr_la",
        evaluation_split="test",
        baseline_by_horizon={15: yb, 60: yb},
    )
    assert [r.horizon_minutes for r in recs] == [15, 60]
    m15 = recs[0].metrics
    assert m15["mae"] == pytest.approx(1.25, abs=1e-6)
    assert m15["mse"] == pytest.approx(2.25, abs=1e-6)
    assert m15["rmse"] == pytest.approx(1.5, abs=1e-6)
    assert 0.9 < m15["r2"] < 1.0
    assert recs[0].baseline_comparison["beats_baseline_mae"] is True
    assert recs[1].baseline_comparison["mae_improvement"] == 0.0


def test_zero_targets_missing_predictions_and_invalid_shapes() -> None:
    """Handle zero regression targets safely and reject NaN/shape mismatches cleanly."""
    # Mixed zero and non-zero targets without dropout masking
    rec_mixed = evaluate_regression(
        np.array([0.0, 20.0, 40.0]),
        np.array([1.0, 22.0, 38.0]),
        model_name="XGBoost",
        model_version="v1",
        dataset_reference="synthetic",
        evaluation_split="test",
        zero_is_missing=False,
    )
    assert rec_mixed.metrics["zero_target_count"] == 1
    assert rec_mixed.metrics["mape_pct"] is not None
    assert any("excluded_1_zero_targets" in w for w in rec_mixed.warnings)

    # All-zero targets -> MAPE omitted cleanly instead of exploding
    rec_all_zero = evaluate_regression(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.1, 0.2, 0.3]),
        model_name="XGBoost",
        model_version="v1",
        dataset_reference="synthetic",
        evaluation_split="test",
        zero_is_missing=False,
    )
    assert rec_all_zero.metrics["mape_pct"] is None
    assert "mape_undefined_all_valid_targets_are_zero" in rec_all_zero.warnings

    # Missing predictions & invalid shapes rejected
    with pytest.raises(EvaluationValidationError, match="non-finite"):
        evaluate_regression(
            np.array([50.0, 60.0]),
            np.array([50.0, np.nan]),
            model_name="m",
            model_version="v1",
            dataset_reference="d",
            evaluation_split="test",
        )
    with pytest.raises(EvaluationValidationError, match="Shape mismatch"):
        evaluate_regression(
            np.array([50.0, 60.0]),
            np.array([[50.0], [60.0]]),
            model_name="m",
            model_version="v1",
            dataset_reference="d",
            evaluation_split="test",
        )


def test_classification_imbalanced_single_class_multiclass_and_threshold_changes() -> None:
    """Verify binary, multiclass, imbalanced warnings, single-class safety, calibration, and thresholds."""
    # Imbalanced deterministic dataset (85% negative, 15% positive)
    yt_imb = np.array([0] * 17 + [1] * 3)
    yp_imb = np.array([0.10] * 15 + [0.45, 0.65] + [0.35, 0.55, 0.85])

    r_th30 = evaluate_classification(
        yt_imb, y_prob=yp_imb, threshold=0.30,
        model_name="logreg", model_version="v1", dataset_reference="risk", evaluation_split="test",
    )
    r_th70 = evaluate_classification(
        yt_imb, y_prob=yp_imb, threshold=0.70,
        model_name="logreg", model_version="v1", dataset_reference="risk", evaluation_split="test",
    )
    assert any("imbalanced_evaluation_split" in w for w in r_th30.warnings)
    assert r_th30.metrics["roc_auc"] is not None
    assert r_th30.metrics["pr_auc"] is not None
    assert r_th30.metrics["recall"] > r_th70.metrics["recall"]
    assert r_th30.metrics["classification_report"]["1"]["support"] == 3.0
    assert sum(sum(row) for row in r_th30.metrics["confusion_matrix"]) == 20

    # Single-class evaluation data must safely omit ROC-AUC / PR-AUC
    r_single = evaluate_classification(
        np.zeros(8, dtype=int), y_prob=np.linspace(0.05, 0.4, 8), threshold=0.50,
        model_name="logreg", model_version="v1", dataset_reference="risk", evaluation_split="test",
    )
    assert r_single.metrics["roc_auc"] is None
    assert r_single.metrics["pr_auc"] is None
    assert "roc_auc_and_pr_auc_undefined_for_single_class_y_true" in r_single.warnings

    # Multiclass 3-class support
    yt_mc = np.array([0, 0, 1, 1, 2, 2])
    yp_mc = np.array([
        [0.8, 0.1, 0.1],
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.6, 0.2],
        [0.1, 0.1, 0.8],
        [0.2, 0.3, 0.5],
    ])
    r_mc = evaluate_classification(
        yt_mc, y_prob=yp_mc, labels=[0, 1, 2],
        model_name="rf", model_version="v1", dataset_reference="multi", evaluation_split="test",
    )
    assert r_mc.metrics["accuracy"] == 1.0
    assert r_mc.metrics["roc_auc"] == 1.0
    assert r_mc.metrics["pr_auc"] == 1.0
    assert np.asarray(r_mc.metrics["confusion_matrix"]).shape == (3, 3)

    # Calibration helper sanity
    cal = evaluate_calibration(yt_imb, yp_imb, n_bins=5)
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert 0.0 <= cal["ece"] <= 1.0


def test_anomaly_unsupervised_never_fabricates_labels_and_synthetic_is_separated() -> None:
    """Unsupervised evaluation omits supervised P/R/F1; synthetic labels require explicit tag."""
    scores = np.array([0.20, 0.35, 0.45, 0.55, 0.72, 0.85, np.nan])
    valid_mask = np.array([True, True, True, True, True, True, False])
    benign_mask = np.array([True, True, True, False, False, False, False])

    rec_unsup = evaluate_anomaly_unsupervised(
        scores,
        selected_threshold=0.60,
        model_name="isolation_forest",
        model_version="A30.1.0",
        dataset_reference="metr_la",
        evaluation_split="test",
        valid_mask=valid_mask,
        benign_mask=benign_mask,
    )
    assert rec_unsup.metrics["labelled_metrics_available"] is False
    assert "precision" not in rec_unsup.metrics
    assert "accuracy" not in rec_unsup.metrics
    assert rec_unsup.metrics["evaluated_count"] == 6
    assert rec_unsup.metrics["excluded_or_outage_count"] == 1
    assert rec_unsup.metrics["flagged_count"] == 2
    assert rec_unsup.metrics["benign_false_positive_rate_pct"] == 0.0

    # Refuses unrecognized label source
    with pytest.raises(UnsupportedEvaluationError):
        evaluate_anomaly_synthetic_or_labeled(
            np.array([0, 1]), np.array([0.2, 0.8]),
            selected_threshold=0.5, model_name="iso", model_version="v1",
            dataset_reference="d", evaluation_split="test", label_source="fake_real_labels",
        )

    rec_syn = evaluate_anomaly_synthetic_or_labeled(
        np.array([0, 0, 1, 1]), np.array([0.2, 0.4, 0.7, 0.9]),
        selected_threshold=0.60, model_name="isolation_forest", model_version="A30.1.0",
        dataset_reference="metr_la_syn", evaluation_split="synthetic_benchmark",
    )
    assert rec_syn.metrics["f1_score"] == 1.0


def test_report_serialization_and_all_seven_plot_generators(tmp_path: Path) -> None:
    """Export JSON/CSV/Markdown reports and generate all 7 evaluation PNG plots cleanly."""
    yt_r = np.array([40.0, 50.0, 60.0, 55.0])
    yp_r = np.array([42.0, 49.0, 59.0, 57.0])
    r1 = evaluate_regression(
        yt_r, yp_r, model_name="XGBoost", model_version="v1",
        dataset_reference="metr_la", evaluation_split="test", horizon_minutes=15,
    )
    yt_c = np.array([0, 0, 0, 1, 1, 1])
    yp_c = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    r2 = evaluate_classification(
        yt_c, y_prob=yp_c, model_name="logreg", model_version="v1",
        dataset_reference="risk", evaluation_split="test",
    )
    comp = compare_evaluation_records([r1, r2])
    out_files = serialize_evaluation_reports([r1, r2], comparison=comp, out_dir=tmp_path / "rep")

    for path_str in out_files.values():
        assert Path(path_str).exists()
    parsed = json.loads(Path(out_files["json"]).read_text(encoding="utf-8"))
    assert parsed["total_records"] == 2

    plots = [
        plot_actual_vs_predicted(yt_r, yp_r, tmp_path / "p1_act_pred.png"),
        plot_residual_distribution(yt_r, yp_r, tmp_path / "p2_resid.png"),
        plot_confusion_matrix(r2.metrics["confusion_matrix"], [0, 1], tmp_path / "p3_cm.png"),
        plot_roc_curve(yt_c, yp_c, tmp_path / "p4_roc.png"),
        plot_pr_curve(yt_c, yp_c, tmp_path / "p5_pr.png"),
        plot_calibration_curve(yt_c, yp_c, tmp_path / "p6_cal.png"),
        plot_anomaly_score_distribution(np.array([0.1, 0.2, 0.4, 0.7, 0.8]), 0.6, tmp_path / "p7_anom.png"),
    ]
    for p in plots:
        assert p.exists() and p.stat().st_size > 1000
