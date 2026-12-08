"""Tests for ROADGUARD A36 Standardized Explanation Output.

Explicitly separates:
1. Synthetic / contract validation tests (unsupported methods, NaN/Inf/bool rejection,
   missing prediction_id on local payloads, optional field handling, zero graph fields).
2. Real saved-model integration tests across Traffic XGBoost, Accident Risk LogReg,
   and Anomaly IsolationForest (global + local standardization, RAG summaries, JSON).
"""

from dataclasses import replace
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
    DOMAIN_TARGET_VARIABLES,
    NON_CAUSAL_DISCLAIMER,
    STANDARDIZED_EXPLANATION_SCHEMA_VERSION,
    SUPPORTED_EXPLANATION_METHODS,
    ExplainabilityValidationError,
    ExplanationScope,
    FeatureContribution,
    GlobalExplanation,
    GlobalFeatureImportanceItem,
    LocalExplanation,
    RoadguardExplainer,
    StandardizedExplanation,
    StandardizedFeatureContribution,
    UnsupportedModelError,
    standardize_explanation,
    standardize_explanations,
)
from backend.app.ml.accident_risk.inference import AccidentRiskRequest
from backend.app.ml.anomaly.events import AnomalyEventService
from backend.app.ml.anomaly.features import ANOMALY_FEATURE_NAMES, build_anomaly_feature_slice
from backend.app.ml.traffic.forecasting_data import DatasetPanel
from backend.app.ml.traffic.inference import ForecastRequest
from backend.app.ml.traffic.xgboost_model import XGBOOST_FEATURE_NAMES


# ==============================================================================
# PART 1: MOCKED / SYNTHETIC STANDARDIZATION & CONTRACT VALIDATION TESTS
# ==============================================================================


def _make_synthetic_local(
    *,
    model_key: str = "traffic_xgboost",
    explainer_method: str = "shap.TreeExplainer",
    shap_val: float = 1.5,
    prediction_id: str = "pred-123",
    entity_identifier: str = "773869",
) -> LocalExplanation:
    c = FeatureContribution(
        feature_name="traffic_speed",
        feature_value=0.5,
        shap_value=shap_val,
        abs_shap_value=abs(shap_val),
        direction="increases_predicted_speed_mph",
        rank=1,
    )
    return LocalExplanation(
        explanation_id="exp-123",
        schema_version="A33.1.0",
        explanation_scope="local",
        prediction_id=prediction_id,
        task_domain="traffic_forecasting",
        dataset_id="metr_la",
        entity_identifier=entity_identifier,
        timestamp="2026-12-07T10:00:00Z",
        model_key=model_key,
        model_name="XGBoost",
        model_version="xgboost-test-15min",
        explainer_method=explainer_method,
        output_space="predicted_speed_mph",
        output_unit="mph",
        base_value=50.0,
        shap_sum=shap_val,
        explained_output_value=50.0 + shap_val,
        additivity_error=0.0,
        predicted_value=50.0 + shap_val,
        prediction_summary={"predicted_value": 50.0 + shap_val},
        feature_schema=("traffic_speed",),
        top_positive_contributors=(c,) if shap_val > 0 else (),
        top_negative_contributors=(),
        all_contributions=(c,),
        generated_at_utc="2026-12-07T10:00:01+00:00",
    )


def test_standardize_synthetic_local_and_optional_entity_handling() -> None:
    """Valid synthetic local explanation standardizes cleanly including optional entity_identifier=None."""
    loc = _make_synthetic_local(entity_identifier="scenario_snapshot_no_road_id")
    std = standardize_explanation(loc, top_k=3)

    assert std.schema_version == STANDARDIZED_EXPLANATION_SCHEMA_VERSION
    assert std.explanation_scope == ExplanationScope.LOCAL.value
    assert std.prediction_id == "pred-123"
    assert std.model_version == "xgboost-test-15min"
    assert std.entity_identifier is None
    assert std.timestamp.endswith("+00:00")
    assert std.target_variable == DOMAIN_TARGET_VARIABLES["traffic_forecasting"]
    assert std.explanation_metadata["graph_explainability_status"] == "NOT_APPLICABLE_BLOCKED_ON_A21"
    # Strictly no fake graph fields exposed
    raw_dict = std.to_dict()
    assert "node_attributions" not in raw_dict
    assert "edge_attributions" not in raw_dict


def test_unsupported_methods_and_models_rejected_cleanly() -> None:
    """Unsupported methods (GNNExplainer, KernelExplainer) and blocked models must raise UnsupportedModelError."""
    bad_method_loc = _make_synthetic_local(explainer_method="shap.KernelExplainer")
    with pytest.raises(UnsupportedModelError, match="Unsupported explanation method"):
        standardize_explanation(bad_method_loc)

    blocked_loc = _make_synthetic_local(model_key="traffic_graph_wavenet", explainer_method="GNNExplainer")
    with pytest.raises(UnsupportedModelError):
        standardize_explanation(blocked_loc)

    with pytest.raises(UnsupportedModelError):
        standardize_explanation({"not": "an explanation"})  # type: ignore[arg-type]


def test_invalid_contributions_prediction_id_and_scope_rejected() -> None:
    """Invalid NaN/Inf/bool values, bad directions, and local payloads without prediction_id must fail."""
    with pytest.raises(ExplainabilityValidationError):
        StandardizedFeatureContribution(
            feature_name="traffic_speed",
            rank=1,
            attribution_role="local_feature_contribution",
            contribution_value=float("nan"),
            abs_contribution_value=1.0,
            contribution_direction="increases_target",
        )
    with pytest.raises(ExplainabilityValidationError):
        StandardizedFeatureContribution(
            feature_name="traffic_speed",
            rank=1,
            attribution_role="local_feature_contribution",
            contribution_value=True,  # type: ignore[arg-type]
            abs_contribution_value=1.0,
            contribution_direction="increases_target",
        )
    with pytest.raises(ExplainabilityValidationError):
        StandardizedFeatureContribution(
            feature_name="traffic_speed",
            rank=1,
            attribution_role="local_feature_contribution",
            contribution_value=1.0,
            abs_contribution_value=1.0,
            contribution_direction="causes_crash",
        )

    loc_no_pred_id = _make_synthetic_local(prediction_id="  ")
    with pytest.raises(ExplainabilityValidationError):
        standardize_explanation(loc_no_pred_id)

    # Global explanation cannot carry prediction_id
    with pytest.raises(ExplainabilityValidationError, match="prediction_id=None"):
        StandardizedExplanation(
            explanation_id="exp-g",
            schema_version=STANDARDIZED_EXPLANATION_SCHEMA_VERSION,
            explanation_scope="global",
            prediction_id="should-be-none",
            task_domain="traffic_forecasting",
            dataset_id="metr_la",
            entity_identifier=None,
            model_name="XGBoost",
            model_version="v1",
            explanation_method=SUPPORTED_EXPLANATION_METHODS[0],
            target_variable="traffic_speed",
            prediction_output_reference=None,
            important_features=(
                StandardizedFeatureContribution(
                    feature_name="traffic_speed",
                    rank=1,
                    attribution_role="global_feature_importance",
                    contribution_value=2.0,
                    abs_contribution_value=2.0,
                    contribution_direction="unsigned_global_importance",
                ),
            ),
            feature_contributions=(
                StandardizedFeatureContribution(
                    feature_name="traffic_speed",
                    rank=1,
                    attribution_role="global_feature_importance",
                    contribution_value=2.0,
                    abs_contribution_value=2.0,
                    contribution_direction="unsigned_global_importance",
                ),
            ),
            contribution_direction_semantics="global",
            timestamp="2026-12-07T00:00:00+00:00",
            warnings_and_limitations=(NON_CAUSAL_DISCLAIMER,),
        )


# ==============================================================================
# PART 2: REAL SAVED-MODEL INTEGRATION TESTS (TRAFFIC, RISK, ANOMALY)
# ==============================================================================


def test_real_global_and_local_standardization_across_all_domains() -> None:
    """Real A33 explanations from Traffic, Risk, and Anomaly standardize into uniform A36 outputs."""
    exp = RoadguardExplainer(background_sample_size=100, random_state=42)

    # 1. Traffic Global & Local
    g_traffic = exp.explain_traffic_global("metr_la", 15)
    std_gt = standardize_explanation(g_traffic, top_k=5)
    assert std_gt.explanation_scope == "global"
    assert std_gt.prediction_id is None
    assert std_gt.prediction_output_reference is None
    assert len(std_gt.important_features) == 5
    assert len(std_gt.feature_contributions) == len(XGBOOST_FEATURE_NAMES)
    assert [c.feature_name for c in std_gt.feature_contributions] == [
        r.feature_name for r in g_traffic.ranked_features
    ]

    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d:
        sid = str(d["sensor_ids"][0])
        obs = [{"timestamp": str(d["timestamps"][i]), "traffic_speed": float(d["raw_data"][i, 0, 0])} for i in range(20, 35)]
    pred_t, loc_t = exp.explain_traffic_local(
        ForecastRequest(dataset_id="metr_la", sensor_id=sid, forecast_horizon_minutes=15, historical_observations=obs)
    )
    std_lt = standardize_explanation(loc_t, top_k=5)
    assert std_lt.explanation_scope == "local"
    assert std_lt.prediction_id == pred_t.prediction_id
    assert std_lt.model_version == pred_t.model_version
    assert std_lt.entity_identifier == sid
    assert std_lt.prediction_output_reference["predicted_value"] == pred_t.predicted_value

    # 2. Risk Local (optional entity_identifier=None, uncalibrated warning preserved)
    req_r = AccidentRiskRequest(
        Weather="Foggy", Road_Type="Highway", Time_of_Day="Night",
        Traffic_Density=2.0, Speed_Limit=100.0, Number_of_Vehicles=4.0,
        Driver_Alcohol=1.0, Road_Condition="Wet", Vehicle_Type="Car",
        Driver_Age=24.0, Driver_Experience=2.0, Road_Light_Condition="No Light",
    )
    pred_r, loc_r = exp.explain_risk_local(req_r, model_id="logistic_regression")
    std_lr = standardize_explanation(loc_r, top_k=5)
    assert std_lr.entity_identifier is None
    assert std_lr.prediction_id == pred_r.prediction_id
    assert std_lr.explanation_method == "shap.LinearExplainer"
    assert any("CALIBRATED" in w for w in std_lr.warnings_and_limitations)
    assert len(std_lr.feature_contributions) == 59

    # 3. Anomaly Local (normalized directions: toward_anomaly / toward_normal)
    svc = AnomalyEventService("metr_la", "isolation_forest")
    b = svc.load()
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d_val:
        panel = DatasetPanel(
            "metr_la", "METR-LA", pd.DatetimeIndex(d_val["timestamps"][:30]),
            tuple(str(s) for s in d_val["sensor_ids"]),
            tuple(str(f) for f in d_val["feature_names"]),
            d_val["raw_data"][:30], 0,
        )
    feat_sl, _, _ = build_anomaly_feature_slice(panel, 0, 30, b["baseline_stats"])
    fvec = feat_sl[20, 0].copy()
    fvec[0] = -4.0
    ev = svc.score_and_format_events(
        feature_matrix=fvec.reshape(1, -1),
        sensor_ids=[panel.sensor_ids[0]],
        timestamps=[panel.timestamps[20]],
        observed_speeds_mph=[18.0],
        consecutive_steps=[3],
    )[0]
    loc_a = exp.explain_anomaly_local(ev, fvec)
    std_la = standardize_explanation(loc_a, top_k=5)
    assert std_la.prediction_id == ev.event_id
    assert std_la.target_variable == "traffic_anomaly_score"
    assert len(std_la.feature_contributions) == len(ANOMALY_FEATURE_NAMES)
    assert any(c.contribution_direction == "toward_anomaly" for c in std_la.important_features)

    # Batch helper + JSON serialization + Group B RAG summary verification
    batch = standardize_explanations([g_traffic, loc_t, loc_r, loc_a], top_k=4)
    assert len(batch) == 4
    for item in batch:
        parsed = json.loads(item.to_json())
        assert parsed["schema_version"] == STANDARDIZED_EXPLANATION_SCHEMA_VERSION
        rag = item.to_rag_summary()
        assert len(rag["top_drivers"]) == 4
        assert NON_CAUSAL_DISCLAIMER in rag["warnings_and_limitations"][0]
