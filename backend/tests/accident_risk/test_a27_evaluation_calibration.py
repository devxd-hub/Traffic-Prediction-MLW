"""Tests for A27 risk evaluation, calibration sufficiency, thresholds, and plots."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.ml.accident_risk import (
    AccidentRiskBaselineConfig,
    AccidentRiskConfig,
    analyze_thresholds,
    compute_calibration_diagnostics,
    compute_detailed_classification_report,
    derive_validation_risk_tiers,
    evaluate_posthoc_calibration,
    run_a27_risk_evaluation,
    run_accident_risk_data_preparation,
    select_operating_threshold,
    train_baseline_models,
)
from backend.tests.accident_risk.test_a24_a25_risk_data import _write_synthetic_raw_dir


def test_detailed_report_handles_both_classes_and_single_class_safely():
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_prob = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)
    rep = compute_detailed_classification_report(y_true, y_prob, threshold=0.50)
    assert rep["status"] == "OK"
    assert rep["roc_auc"] == pytest.approx(1.0)
    assert rep["pr_auc"] == pytest.approx(1.0)
    assert rep["false_positive_rate"] == pytest.approx(0.0)
    assert rep["false_negative_rate"] == pytest.approx(0.0)
    assert rep["support_class_0"] == 2
    assert rep["support_class_1"] == 2

    # Single-class test subset must explicitly warn and set undefined_metrics cleanly
    single_y = np.zeros(5, dtype=np.int64)
    single_p = np.array([0.1, 0.2, 0.3, 0.6, 0.7])
    single_rep = compute_detailed_classification_report(single_y, single_p, threshold=0.50)
    assert single_rep["status"] == "SINGLE_CLASS_WARNING"
    assert single_rep["roc_auc"] is None
    assert single_rep["pr_auc"] is None
    assert single_rep["undefined_metrics"] == ["roc_auc", "pr_auc"]
    assert single_rep["false_negative_rate"] is None
    assert single_rep["false_positive_rate"] == pytest.approx(0.4)


def test_calibration_diagnostics_and_sufficiency_gate():
    rng = np.random.default_rng(12)
    # Case 1: Sufficient, well-ordered validation scores -> gate ALLOWS calibration
    n = 300
    x_val = rng.normal(0.0, 1.5, size=n)
    p_true_v = 1.0 / (1.0 + np.exp(-(x_val)))
    y_val = rng.binomial(1, p_true_v)
    p_val = 1.0 / (1.0 + np.exp(-0.5 * x_val))  # under-confident well-ordered scores

    x_test = rng.normal(0.0, 1.5, size=n)
    y_test = rng.binomial(1, 1.0 / (1.0 + np.exp(-(x_test))))
    p_test = 1.0 / (1.0 + np.exp(-0.5 * x_test))

    cal_good = evaluate_posthoc_calibration(y_val, p_val, y_test, p_test)
    assert cal_good["calibration_applied"] is True
    assert cal_good["status"] == "APPLIED"
    assert cal_good["platt_sigmoid_test"]["slope"] > 0.0

    # Case 2: Small inverted validation set -> gate REJECTS calibration
    y_small = np.array([0] * 40 + [1] * 15, dtype=np.int64)
    p_small = np.linspace(0.8, 0.2, num=55)  # negatively correlated with labels
    cal_bad = evaluate_posthoc_calibration(y_small, p_small, y_test, p_test)
    assert cal_bad["calibration_applied"] is False
    assert cal_bad["status"] == "NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA"
    assert len(cal_bad["sufficiency_reasons"]) >= 3

    diag = compute_calibration_diagnostics(y_test, p_test, n_bins=5)
    assert sum(b["count"] for b in diag["reliability_bins"]) == len(y_test)


def test_thresholds_and_validation_quantile_tiers():
    y_val = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    p_val = np.array([0.2, 0.3, 0.4, 0.45, 0.7, 0.8], dtype=np.float64)
    y_test = np.array([0, 0, 1, 1], dtype=np.int64)
    p_test = np.array([0.25, 0.46, 0.65, 0.85], dtype=np.float64)

    sweep = analyze_thresholds(y_test, p_test, thresholds=(0.40, 0.50, 0.70))
    assert [r["threshold"] for r in sweep] == [0.40, 0.50, 0.70]
    sel = select_operating_threshold(y_val, p_val, candidate_thresholds=(0.40, 0.45, 0.50))
    assert sel["selected_threshold"] == 0.45

    tiers = derive_validation_risk_tiers(p_val, p_test, y_test)
    assert tiers["cutoffs"]["low_max_exclusive"] < tiers["cutoffs"]["moderate_max_exclusive"]
    assert sum(t["test_count"] for t in tiers["test_tier_breakdown"]) == len(y_test)


def test_end_to_end_a27_pipeline_and_real_outputs(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_raw_dir(raw_dir)
    rcfg = AccidentRiskConfig(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        road_network_dir=tmp_path / "missing_road",
        traffic_harmonized_parquet=tmp_path / "missing_traffic.parquet",
    )
    run_accident_risk_data_preparation(rcfg)
    mcfg = AccidentRiskBaselineConfig(
        models_dir=tmp_path / "models",
        rf_n_estimators=15,
        xgb_n_estimators=12,
    )
    train_baseline_models(risk_cfg=rcfg, model_cfg=mcfg, save_artifacts=True)

    out = run_a27_risk_evaluation(risk_cfg=rcfg, models_dir=mcfg.models_dir)
    assert Path(out["evaluation_json"]).exists()
    assert Path(out["comparison_csv"]).exists()
    assert Path(out["evaluation_md"]).exists()
    for p_str in out["plots"].values():
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 0

    # Verify real repository evaluation report exists with calibration status intact
    real_json = Path("E:/PROJECTS/ROADGUARD-1/reports/accident_risk/evaluation/evaluation_report.json")
    assert real_json.exists()
    parsed = json.loads(real_json.read_text(encoding="utf-8"))
    assert parsed["highlights"]["selected_recommended_model"] == "logistic_regression"
    assert parsed["models"]["logistic_regression"]["calibration_analysis"]["calibration_applied"] is False
