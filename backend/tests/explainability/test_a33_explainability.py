"""Comprehensive tests for ROADGUARD A33 Model Explainability (unit + real artifacts).

Clearly separates:
1. Synthetic / error-contract unit tests (unsupported models, missing artifacts,
   feature-order validation, sensor-outage refusal, JSON serialization).
2. Real saved-artifact tests against trained A19 XGBoost, A26/A28 Risk models,
   and A30/A32 IsolationForest bundles on train-split backgrounds.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import (
    EXPLAINABILITY_SCHEMA_VERSION,
    NON_CAUSAL_DISCLAIMER,
    ExplainabilityArtifactError,
    ExplainabilityValidationError,
    ExplanationScope,
    GlobalExplanation,
    LocalExplanation,
    RoadguardExplainer,
    UnsupportedModelError,
)
from backend.app.ml.accident_risk.inference import AccidentRiskRequest
from backend.app.ml.anomaly.events import AnomalyEventService, ObservationStatus
from backend.app.ml.anomaly.features import ANOMALY_FEATURE_NAMES, build_anomaly_feature_slice
from backend.app.ml.traffic.forecasting_data import DatasetPanel
from backend.app.ml.traffic.inference import ForecastRequest
from backend.app.ml.traffic.xgboost_model import XGBOOST_FEATURE_NAMES


# ==============================================================================
# PART 1: CONTRACT, ERROR-HANDLING & EXCLUSION UNIT TESTS
# ==============================================================================


@pytest.mark.parametrize(
    "excluded_key",
    [
        "traffic_graph_wavenet",
        "traffic_lstm",
        "anomaly_autoencoder",
        "anomaly_local_outlier_factor",
        "nonexistent_model",
    ],
)
def test_unsupported_or_blocked_models_fail_cleanly(excluded_key: str) -> None:
    """Blocked (Graph WaveNet) and excluded models must fail explicitly with UnsupportedModelError."""
    exp = RoadguardExplainer()
    with pytest.raises(UnsupportedModelError):
        exp.assert_model_supported(excluded_key)


def test_missing_artifacts_raise_controlled_error(tmp_path: Path) -> None:
    """Missing model or split artifacts must raise ExplainabilityArtifactError, never silently fabricate."""
    exp = RoadguardExplainer(
        traffic_models_dir=tmp_path / "no_traffic_models",
        traffic_splits_dir=tmp_path / "no_splits",
        risk_models_dir=tmp_path / "no_risk_models",
        risk_processed_dir=tmp_path / "no_risk_proc",
        anomaly_models_dir=tmp_path / "no_anomaly_models",
    )
    with pytest.raises(ExplainabilityArtifactError):
        exp.explain_traffic_global("metr_la", 15)
    with pytest.raises(ExplainabilityArtifactError):
        exp.explain_risk_global("logistic_regression")
    with pytest.raises(ExplainabilityArtifactError):
        exp.explain_anomaly_global("metr_la")


def test_global_background_shape_validation() -> None:
    """Custom background matrices with invalid column counts must raise ExplainabilityValidationError."""
    exp = RoadguardExplainer()
    bad_bg = np.zeros((5, 3), dtype=np.float32)
    with pytest.raises(ExplainabilityValidationError):
        exp.explain_traffic_global("metr_la", 15, background_matrix=bad_bg)
    with pytest.raises(ExplainabilityValidationError):
        exp.explain_anomaly_global("metr_la", background_matrix=bad_bg)


def test_outage_anomaly_event_cannot_be_explained_as_disruption() -> None:
    """Zero-speed sensor outages (SENSOR_OUTAGE_EXCLUDED) must be refused cleanly."""
    exp = RoadguardExplainer()
    svc = AnomalyEventService("metr_la", "isolation_forest")
    outage_event = svc.score_and_format_events(
        feature_matrix=None,
        sensor_ids=["773869"],
        timestamps=["2012-03-01T08:00:00Z"],
        observed_speeds_mph=[0.0],
    )[0]
    assert outage_event.detection_status == ObservationStatus.SENSOR_OUTAGE_EXCLUDED.value

    with pytest.raises(ExplainabilityValidationError, match="SENSOR_OUTAGE_EXCLUDED"):
        exp.explain_anomaly_local(outage_event, np.zeros(len(ANOMALY_FEATURE_NAMES), dtype=np.float32))


def test_invalid_anomaly_feature_vector_raises_validation_error() -> None:
    """Wrong vector length or NaN/Inf inputs on valid anomaly events must raise ExplainabilityValidationError."""
    exp = RoadguardExplainer()
    svc = AnomalyEventService("metr_la", "isolation_forest")
    valid_event = svc.score_and_format_events(
        feature_matrix=np.zeros((1, len(ANOMALY_FEATURE_NAMES)), dtype=np.float32),
        sensor_ids=["773869"],
        timestamps=["2012-03-01T08:00:00Z"],
        observed_speeds_mph=[55.0],
    )[0]

    with pytest.raises(ExplainabilityValidationError, match="length"):
        exp.explain_anomaly_local(valid_event, [1.0, 2.0])

    bad_vec = np.zeros(len(ANOMALY_FEATURE_NAMES), dtype=np.float32)
    bad_vec[0] = np.nan
    with pytest.raises(ExplainabilityValidationError, match="non-finite"):
        exp.explain_anomaly_local(valid_event, bad_vec)


# ==============================================================================
# PART 2: REAL ARTIFACT INTEGRATION TESTS (TRAINED A19 / A26-A28 / A30-A32)
# ==============================================================================


def test_real_traffic_xgboost_global_and_local_explainability() -> None:
    """Real METR-LA 15m XGBoost global + local TreeSHAP must verify schema, additivity, and JSON contract."""
    exp = RoadguardExplainer(background_sample_size=64, random_state=42)

    g_exp = exp.explain_traffic_global("metr_la", horizon_minutes=15)
    assert isinstance(g_exp, GlobalExplanation)
    assert g_exp.schema_version == EXPLAINABILITY_SCHEMA_VERSION
    assert g_exp.explanation_scope == ExplanationScope.GLOBAL.value
    assert g_exp.background_split == "train"
    assert g_exp.feature_schema == XGBOOST_FEATURE_NAMES
    assert len(g_exp.ranked_features) == len(XGBOOST_FEATURE_NAMES) == 17
    assert g_exp.ranked_features[0].rank == 1
    assert g_exp.ranked_features[0].mean_abs_shap >= g_exp.ranked_features[1].mean_abs_shap

    g_dict = g_exp.to_dict()
    assert json.loads(json.dumps(g_dict))["explanation_scope"] == "global"

    # Build real historical window from metr_la_val.npz
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d:
        sid = str(d["sensor_ids"][0])
        obs = [
            {"timestamp": str(d["timestamps"][i]), "traffic_speed": float(d["raw_data"][i, 0, 0])}
            for i in range(20, 35)
        ]

    req = ForecastRequest(
        dataset_id="metr_la",
        sensor_id=sid,
        forecast_horizon_minutes=15,
        historical_observations=obs,
    )
    pred, local_exp = exp.explain_traffic_local(req, top_k=5)
    assert isinstance(local_exp, LocalExplanation)
    assert local_exp.explanation_scope == ExplanationScope.LOCAL.value
    assert local_exp.prediction_id == pred.prediction_id
    assert local_exp.model_version == pred.model_version
    assert local_exp.feature_schema == XGBOOST_FEATURE_NAMES
    assert len(local_exp.all_contributions) == 17
    assert local_exp.additivity_error < 1e-3
    assert local_exp.non_causal_disclaimer == NON_CAUSAL_DISCLAIMER

    # Exact feature order / attribution non-NaN check
    for item in local_exp.all_contributions:
        assert np.isfinite(item.shap_value)
    loc_json = json.loads(json.dumps(local_exp.to_dict()))
    assert loc_json["prediction_id"] == pred.prediction_id


@pytest.mark.parametrize("model_id", ["logistic_regression", "random_forest", "xgboost"])
def test_real_accident_risk_models_global_and_local_explainability(model_id: str) -> None:
    """All three trained A26 risk baselines (LogReg primary + RF/XGB) must explain consistently with schema."""
    exp = RoadguardExplainer(background_sample_size=80, random_state=42)

    g_exp = exp.explain_risk_global(model_id=model_id)
    assert g_exp.explanation_scope == ExplanationScope.GLOBAL.value
    assert g_exp.background_split == "train"
    assert len(g_exp.feature_schema) == 59
    assert len(g_exp.ranked_features) == 59

    req = AccidentRiskRequest(
        Weather="Foggy",
        Road_Type="Highway",
        Time_of_Day="Night",
        Traffic_Density=2.0,
        Speed_Limit=100.0,
        Number_of_Vehicles=4.0,
        Driver_Alcohol=1.0,
        Road_Condition="Wet",
        Vehicle_Type="Car",
        Driver_Age=24.0,
        Driver_Experience=2.0,
        Road_Light_Condition="No Light",
    )
    pred, local_exp = exp.explain_risk_local(req, model_id=model_id, top_k=5)
    assert local_exp.explanation_scope == ExplanationScope.LOCAL.value
    assert local_exp.prediction_id == pred.prediction_id
    assert local_exp.model_name == pred.model_name
    assert local_exp.model_version == pred.model_version
    assert len(local_exp.all_contributions) == 59
    assert local_exp.additivity_error < 1e-4
    assert "NOT_CALIBRATED" in pred.calibration_status


def test_real_anomaly_isolation_forest_global_and_local_explainability() -> None:
    """Real IsolationForest TreeSHAP must emit depth explanations with explicit non-incident disclaimer."""
    exp = RoadguardExplainer(background_sample_size=64, random_state=42)
    g_exp = exp.explain_anomaly_global("pems_bay", model_id="isolation_forest")
    assert g_exp.explanation_scope == ExplanationScope.GLOBAL.value
    assert g_exp.feature_schema == ANOMALY_FEATURE_NAMES
    assert len(g_exp.ranked_features) == 10

    svc = AnomalyEventService("pems_bay", "isolation_forest")
    b = svc.load()
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/pems_bay_val.npz", allow_pickle=False) as d:
        panel = DatasetPanel(
            "pems_bay",
            "PEMS-BAY",
            pd.DatetimeIndex(d["timestamps"][:30]),
            tuple(str(s) for s in d["sensor_ids"]),
            tuple(str(f) for f in d["feature_names"]),
            d["raw_data"][:30],
            0,
        )
    feat_sl, _, _ = build_anomaly_feature_slice(panel, 0, 30, b["baseline_stats"])
    fvec = feat_sl[20, 0]
    ev = svc.score_and_format_events(
        feature_matrix=fvec.reshape(1, -1),
        sensor_ids=[panel.sensor_ids[0]],
        timestamps=[panel.timestamps[20]],
        observed_speeds_mph=[float(panel.data[20, 0, 0])],
    )[0]

    local_exp = exp.explain_anomaly_local(ev, fvec, top_k=4)
    assert local_exp.explanation_scope == ExplanationScope.LOCAL.value
    assert local_exp.prediction_id == ev.event_id
    assert local_exp.output_space == "mean_isolation_path_depth"
    assert len(local_exp.all_contributions) == 10
    assert "zero labeled crash or incident" in local_exp.non_causal_disclaimer or "does not confirm crashes" in local_exp.non_causal_disclaimer
