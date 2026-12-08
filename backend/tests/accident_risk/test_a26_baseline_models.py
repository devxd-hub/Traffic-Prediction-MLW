"""Tests for A26 baseline accident risk models, evaluation, and serialization."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.accident_risk import (
    AccidentRiskBaselineConfig,
    AccidentRiskConfig,
    RiskModelPrediction,
    TARGET_COLUMN,
    evaluate_binary_risk_predictions,
    evaluate_models_on_splits,
    extract_feature_matrix,
    extract_model_feature_importance,
    load_trained_risk_model,
    load_validated_risk_splits,
    predict_risk_with_bundle,
    run_accident_risk_data_preparation,
    train_baseline_models,
)
from backend.tests.accident_risk.test_a24_a25_risk_data import _write_synthetic_raw_dir
from training.accident_risk.train_baselines import run_train_risk_baselines


def test_load_validated_splits_blocks_leakage_and_missing_values(tmp_path: Path):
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

    tr, va, te, feat_cols, audit = load_validated_risk_splits(rcfg)
    assert len(tr) + len(va) + len(te) == 60
    assert audit["feature_count"] == len(feat_cols)

    # Inject banned leakage feature into schema -> must raise
    schema_path = rcfg.processed_dir / "schemas" / "feature_schema.json"
    bad_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    bad_schema["model_ready_feature_columns"].append("Accident_Severity")
    schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="Target leakage detected"):
        load_validated_risk_splits(rcfg)


def test_train_save_load_predict_and_feature_importance(tmp_path: Path):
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
        random_state=42,
        models_dir=tmp_path / "models",
        rf_n_estimators=20,
        xgb_n_estimators=15,
    )

    out = run_train_risk_baselines(risk_cfg=rcfg, model_cfg=mcfg)
    assert Path(out["comparison_json"]).exists()
    assert Path(out["comparison_csv"]).exists()
    assert Path(out["importance_json"]).exists()
    assert Path(out["importance_md"]).exists()

    _, val_df, test_df, feat_cols, _ = load_validated_risk_splits(rcfg)

    for model_id in ("logistic_regression", "random_forest", "xgboost"):
        bundle = load_trained_risk_model(model_id, models_dir=mcfg.models_dir)
        assert bundle.model_identifier == model_id
        assert list(bundle.feature_schema) == feat_cols
        assert bundle.artifact_path.exists()

        preds = predict_risk_with_bundle(bundle, test_df)
        assert len(preds) == len(test_df)
        sample = preds[0]
        assert isinstance(sample, RiskModelPrediction)
        assert sample.predicted_class in (0, 1)
        assert 0.0 <= sample.predicted_probability <= 1.0
        assert sample.relative_risk_tier in ("LOW", "MODERATE", "HIGH")
        assert sample.model_identifier == model_id
        assert sample.training_dataset_reference.endswith("train.parquet")
        assert "random_state" in sample.training_configuration

        # Feature-importance extraction
        imp = extract_model_feature_importance(bundle, val_df, random_state=42)
        assert imp["model_identifier"] == model_id
        assert len(imp["top_features"]) == 15

    # Missing required feature or wrong NaN raises ValueError
    logreg_bundle = load_trained_risk_model("logistic_regression", models_dir=mcfg.models_dir)
    with pytest.raises(ValueError, match="missing required features"):
        predict_risk_with_bundle(logreg_bundle, test_df.drop(columns=[feat_cols[0]]))

    bad_nan_df = test_df.copy()
    bad_nan_df.loc[bad_nan_df.index[0], feat_cols[0]] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        extract_feature_matrix(bad_nan_df, feat_cols)


def test_separated_evaluation_metrics():
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_prob = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    metrics = evaluate_binary_risk_predictions(y_true, y_prob)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_real_saved_a26_artifacts_load_and_predict():
    models_dir = Path("E:/PROJECTS/ROADGUARD-1/models/accident_risk/baseline")
    _, _, test_df, _, _ = load_validated_risk_splits(AccidentRiskConfig())
    for model_id in ("logistic_regression", "random_forest", "xgboost"):
        bundle = load_trained_risk_model(model_id, models_dir=models_dir)
        preds = predict_risk_with_bundle(bundle, test_df.head(5))
        assert len(preds) == 5
        assert all(p.model_identifier == model_id for p in preds)
