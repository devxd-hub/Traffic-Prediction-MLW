"""Tests for A28 reusable accident-risk inference module (real & fixture)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.accident_risk import (
    AccidentRiskBaselineConfig,
    AccidentRiskConfig,
    AccidentRiskEngine,
    AccidentRiskPrediction,
    AccidentRiskRequest,
    REQUIRED_RAW_INPUT_FIELDS,
    RiskArtifactCompatibilityError,
    RiskArtifactNotFoundError,
    RiskValidationError,
    extract_feature_matrix,
    load_risk_inference_engine,
    load_trained_risk_model,
    load_validated_risk_splits,
    predict_accident_risk,
    predict_accident_risk_batch,
    run_a27_risk_evaluation,
    run_accident_risk_data_preparation,
    train_baseline_models,
)
from backend.tests.accident_risk.test_a24_a25_risk_data import _write_synthetic_raw_dir


def _valid_sample_payload() -> dict:
    return {
        "Weather": "Rainy",
        "Road_Type": "Highway",
        "Time_of_Day": "Evening",
        "Traffic_Density": 2.0,
        "Speed_Limit": 100.0,
        "Number_of_Vehicles": 3.0,
        "Driver_Alcohol": 0.0,
        "Road_Condition": "Wet",
        "Vehicle_Type": "Car",
        "Driver_Age": 38.0,
        "Driver_Experience": 12.0,
        "Road_Light_Condition": "Artificial Light",
    }


def _setup_fixture_artifacts(tmp_path: Path):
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
    eval_out = run_a27_risk_evaluation(risk_cfg=rcfg, models_dir=mcfg.models_dir)
    return rcfg, mcfg, Path(eval_out["evaluation_json"])


def test_real_artifact_loading_and_preprocessing_parity():
    """Real inference test using A26 saved Logistic Regression + A25 splits + A27 metadata."""
    engine = load_risk_inference_engine()
    info = engine.get_model_info()
    assert info["model_name"] == "logistic_regression"
    assert info["model_version"] == "A26.1.0-logreg"
    assert info["decision_threshold"] == pytest.approx(0.40)
    assert info["calibration_status"].startswith("NOT_CALIBRATED")
    assert info["model_ready_feature_count"] == 59

    # Predict cleanly on a real scenario input and inspect output schema
    pred = engine.predict(_valid_sample_payload())
    assert isinstance(pred, AccidentRiskPrediction)
    payload = pred.to_dict()
    assert set(payload.keys()) == {
        "prediction_id",
        "target_definition",
        "road_or_geographical_identifier",
        "prediction_timestamp",
        "prediction_horizon",
        "predicted_class",
        "relative_risk_score",
        "risk_category",
        "decision_threshold",
        "model_name",
        "model_version",
        "calibration_status",
        "warnings",
    }
    assert pred.road_or_geographical_identifier is None
    assert pred.prediction_horizon == "condition_based_scenario_snapshot"
    assert pred.predicted_class in (0, 1)
    assert 0.0 <= pred.relative_risk_score <= 1.0
    assert pred.risk_category in (
        "LOW_RELATIVE_RISK",
        "MODERATE_RELATIVE_RISK",
        "ELEVATED_RELATIVE_RISK",
    )
    assert pred.decision_threshold == pytest.approx(0.40)
    assert "NOT_CALIBRATED" in pred.calibration_status
    assert len(pred.warnings) >= 1

    # Verify exact numerical parity against real saved A25 test.parquet rows without missing fields
    raw_df = pd.read_parquet("E:/PROJECTS/ROADGUARD-1/datasets/processed/accident_risk/accident_risk_prepared.parquet")
    clean_test_rows = raw_df[
        (raw_df["split"] == "test") & (raw_df["missing_feature_count"] == 0)
    ].head(8)
    assert len(clean_test_rows) > 0

    _, _, test_norm, feat_cols, _ = load_validated_risk_splits(AccidentRiskConfig())
    bundle = load_trained_risk_model("logistic_regression")

    reqs = [
        AccidentRiskRequest(**{col: row[col] for col in REQUIRED_RAW_INPUT_FIELDS})
        for _, row in clean_test_rows.iterrows()
    ]
    inf_preds = predict_accident_risk_batch(reqs, engine=engine)

    matched_norm = test_norm.set_index("record_id").loc[clean_test_rows["record_id"]]
    x_ref = extract_feature_matrix(matched_norm, feat_cols)
    ref_probs = bundle.estimator.predict_proba(x_ref)[:, 1]

    for p_inf, p_ref in zip(inf_preds, ref_probs):
        assert p_inf.relative_risk_score == pytest.approx(round(float(p_ref), 6), abs=1e-5)


def test_input_validation_missing_features_and_invalid_values(tmp_path: Path):
    rcfg, mcfg, eval_json = _setup_fixture_artifacts(tmp_path)
    engine = AccidentRiskEngine(
        models_dir=mcfg.models_dir,
        processed_dir=rcfg.processed_dir,
        evaluation_report_path=eval_json,
        allow_missing_feature_values=False,
    )

    # Missing key
    bad_missing = _valid_sample_payload()
    bad_missing.pop("Weather")
    with pytest.raises(RiskValidationError, match="Missing required input features"):
        engine.predict(bad_missing)

    # Unexpected key
    bad_extra = _valid_sample_payload()
    bad_extra["Accident_Severity"] = "High"
    with pytest.raises(RiskValidationError, match="Unexpected / unsupported"):
        engine.predict(bad_extra)

    # None feature rejected when allow_missing_feature_values=False
    bad_none = _valid_sample_payload()
    bad_none["Speed_Limit"] = None
    with pytest.raises(RiskValidationError, match="Missing value"):
        engine.predict(bad_none)

    # Invalid category
    bad_cat = _valid_sample_payload()
    bad_cat["Weather"] = "Hailstorm"
    with pytest.raises(RiskValidationError, match="Invalid category"):
        engine.predict(bad_cat)

    # Invalid numeric range & bool & impossible Experience > Age
    bad_spd = _valid_sample_payload()
    bad_spd["Speed_Limit"] = 999.0
    with pytest.raises(RiskValidationError, match="outside supported schema bounds"):
        engine.predict(bad_spd)

    bad_bool = _valid_sample_payload()
    bad_bool["Driver_Age"] = True
    with pytest.raises(RiskValidationError, match="must be numeric, not bool"):
        engine.predict(bad_bool)

    bad_exp = _valid_sample_payload()
    bad_exp["Driver_Age"] = 22.0
    bad_exp["Driver_Experience"] = 25.0
    with pytest.raises(RiskValidationError, match="cannot exceed Driver_Age"):
        engine.predict(bad_exp)

    # Empty batch rejected
    with pytest.raises(RiskValidationError):
        engine.predict_batch([])


def test_missing_value_policy_threshold_override_and_artifact_errors(tmp_path: Path):
    rcfg, mcfg, eval_json = _setup_fixture_artifacts(tmp_path)

    # 1. Opt-in missing value handling sets flags cleanly & records explicit warning
    opt_engine = AccidentRiskEngine(
        models_dir=mcfg.models_dir,
        processed_dir=rcfg.processed_dir,
        evaluation_report_path=eval_json,
        allow_missing_feature_values=True,
    )
    payload_missing = _valid_sample_payload()
    payload_missing["Speed_Limit"] = None
    payload_missing["Weather"] = None
    p_opt = predict_accident_risk(payload_missing, engine=opt_engine)
    assert any("frozen A25 train policy" in w for w in p_opt.warnings)

    # 2. Threshold override changes predicted_class without altering relative_risk_score
    low_th_engine = AccidentRiskEngine(
        models_dir=mcfg.models_dir,
        processed_dir=rcfg.processed_dir,
        evaluation_report_path=eval_json,
        decision_threshold_override=0.05,
    )
    high_th_engine = AccidentRiskEngine(
        models_dir=mcfg.models_dir,
        processed_dir=rcfg.processed_dir,
        evaluation_report_path=eval_json,
        decision_threshold_override=0.95,
    )
    p_low = low_th_engine.predict(_valid_sample_payload())
    p_high = high_th_engine.predict(_valid_sample_payload())
    assert p_low.relative_risk_score == p_high.relative_risk_score
    assert p_low.predicted_class == 1
    assert p_high.predicted_class == 0

    # 3. Missing preprocessing or model artifacts raise controlled errors
    (rcfg.processed_dir / "preprocessing_metadata.json").unlink()
    broken_prep = AccidentRiskEngine(
        models_dir=mcfg.models_dir, processed_dir=rcfg.processed_dir, evaluation_report_path=eval_json
    )
    with pytest.raises(RiskArtifactNotFoundError, match="preprocessing_metadata"):
        broken_prep.load()

    (mcfg.models_dir / "logistic_regression" / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(RiskArtifactCompatibilityError):
        AccidentRiskEngine(
            models_dir=mcfg.models_dir,
            processed_dir=tmp_path / "does_not_matter",
        ).load()
