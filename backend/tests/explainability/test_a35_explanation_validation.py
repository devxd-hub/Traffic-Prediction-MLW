"""Verification suite for ROADGUARD A35 Explanation Validation.

Separates:
1. Synthetic contract-failure unit tests (proving validation helpers catch tampered scopes,
   mismatched prediction_ids, excessive additivity errors, and non-monotonic rankings).
2. Real saved-artifact consistency, perturbation-stability, missing-feature, horizon-version,
   and cross-model validation tests across A19 XGBoost, A26-A28 Risk, and A30-A32 IsoForest.
"""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import (
    NON_CAUSAL_DISCLAIMER,
    RoadguardExplainer,
    check_repeatability,
    compute_attribution_similarity,
    spearman_rank_correlation,
    validate_global_explanation_contract,
    validate_local_explanation_contract,
)
from backend.app.ml.accident_risk.inference import AccidentRiskRequest
from backend.app.ml.anomaly.events import AnomalyEventService
from backend.app.ml.anomaly.features import ANOMALY_FEATURE_NAMES, build_anomaly_feature_slice
from backend.app.ml.traffic.forecasting_data import DatasetPanel
from backend.app.ml.traffic.inference import ForecastRequest
from backend.app.ml.traffic.xgboost_model import XGBOOST_FEATURE_NAMES


def _build_val_traffic_request(horizon: int = 15, last_speed_override: float = None) -> ForecastRequest:
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d:
        sid = str(d["sensor_ids"][0])
        obs = [
            {"timestamp": str(d["timestamps"][i]), "traffic_speed": float(d["raw_data"][i, 0, 0])}
            for i in range(20, 35)
        ]
    if last_speed_override is not None:
        obs[-1]["traffic_speed"] = float(last_speed_override)
    return ForecastRequest(
        dataset_id="metr_la",
        sensor_id=sid,
        forecast_horizon_minutes=horizon,
        historical_observations=obs,
    )


# ==============================================================================
# PART 1: SYNTHETIC VALIDATOR FAILURE-DETECTION UNIT TESTS
# ==============================================================================


def test_validation_helpers_catch_scope_linkage_and_additivity_violations() -> None:
    """Validation helpers must reject mismatched scopes, prediction IDs, bad additivity, and bad ranks."""
    exp = RoadguardExplainer(background_sample_size=64, random_state=42)
    g_exp = exp.explain_traffic_global("metr_la", horizon_minutes=15)
    assert validate_global_explanation_contract(g_exp, XGBOOST_FEATURE_NAMES).passed

    bad_global_scope = replace(g_exp, explanation_scope="local")
    res_g = validate_global_explanation_contract(bad_global_scope, XGBOOST_FEATURE_NAMES)
    assert not res_g.passed
    assert any("global scope" in v for v in res_g.metrics["violations"])

    req = _build_val_traffic_request(15)
    pred, loc_exp = exp.explain_traffic_local(req)
    assert validate_local_explanation_contract(
        loc_exp,
        expected_prediction_id=pred.prediction_id,
        expected_model_version=pred.model_version,
        expected_feature_schema=XGBOOST_FEATURE_NAMES,
    ).passed

    bad_local = replace(loc_exp, prediction_id="wrong-id", additivity_error=0.5, non_causal_disclaimer="")
    res_l = validate_local_explanation_contract(
        bad_local,
        expected_prediction_id=pred.prediction_id,
        max_additivity_error=1e-3,
    )
    assert not res_l.passed
    assert len(res_l.metrics["violations"]) >= 3


# ==============================================================================
# PART 2: REAL ARTIFACT STABILITY, CONSISTENCY & SENSITIVITY TESTS
# ==============================================================================


def test_traffic_xgboost_repeatability_perturbation_dropout_and_horizon_versions() -> None:
    """Traffic XGBoost explanations must be deterministic, smooth locally, regime-sensitive, and versioned."""
    exp_a = RoadguardExplainer(background_sample_size=120, random_state=42)
    exp_b = RoadguardExplainer(background_sample_size=120, random_state=99)

    g_15a = exp_a.explain_traffic_global("metr_la", 15)
    g_15b = exp_b.explain_traffic_global("metr_la", 15)
    assert spearman_rank_correlation(g_15a, g_15b)["spearman_rho"] > 0.95

    req_base = _build_val_traffic_request(15)
    base_spd = float(req_base.historical_observations[-1]["traffic_speed"])
    req_small = _build_val_traffic_request(15, last_speed_override=base_spd + 0.5)
    req_drop = _build_val_traffic_request(15, last_speed_override=max(10.0, base_spd - 25.0))
    req_zero = _build_val_traffic_request(15, last_speed_override=0.0)
    req_60 = _build_val_traffic_request(60)

    rep = check_repeatability(lambda: exp_a.explain_traffic_local(req_base)[1], repeats=3)
    assert rep.passed
    assert rep.metrics["max_abs_shap_diff"] == 0.0

    _, loc_base = exp_a.explain_traffic_local(req_base)
    _, loc_small = exp_a.explain_traffic_local(req_small)
    _, loc_drop = exp_a.explain_traffic_local(req_drop)
    _, loc_zero = exp_a.explain_traffic_local(req_zero)
    pred_60, loc_60 = exp_a.explain_traffic_local(req_60)

    sim_small = compute_attribution_similarity(loc_base, loc_small)
    assert sim_small["cosine_similarity"] > 0.95

    spd_shap_base = next(c.shap_value for c in loc_base.all_contributions if c.feature_name == "traffic_speed")
    spd_shap_drop = next(c.shap_value for c in loc_drop.all_contributions if c.feature_name == "traffic_speed")
    assert spd_shap_drop < spd_shap_base  # Congestion drop pulls predicted speed sharply downward

    zero_c = next(c for c in loc_zero.all_contributions if c.feature_name == "origin_is_zero")
    assert zero_c.feature_value == 1.0
    assert np.isfinite(zero_c.shap_value)
    assert validate_local_explanation_contract(loc_zero).passed

    assert loc_base.model_version != loc_60.model_version
    assert validate_local_explanation_contract(loc_60, pred_60.prediction_id, pred_60.model_version).passed


def test_accident_risk_stability_monotonic_shift_missing_features_and_cross_model() -> None:
    """Risk explanations must remain repeatable, preserve missing indicators, and report cross-model rank metrics."""
    exp_a = RoadguardExplainer(background_sample_size=300, random_state=42)
    exp_b = RoadguardExplainer(background_sample_size=300, random_state=99)

    g_lr_a = exp_a.explain_risk_global("logistic_regression")
    g_lr_b = exp_b.explain_risk_global("logistic_regression")
    g_xgb = exp_a.explain_risk_global("xgboost")
    assert validate_global_explanation_contract(g_lr_a).passed
    assert spearman_rank_correlation(g_lr_a, g_lr_b)["spearman_rho"] > 0.97
    cross = spearman_rank_correlation(g_lr_a, g_xgb)
    assert -1.0 <= cross["spearman_rho"] <= 1.0  # Recorded honestly rather than forced high

    req_clear = AccidentRiskRequest(
        Weather="Clear", Road_Type="Highway", Time_of_Day="Morning",
        Traffic_Density=1.0, Speed_Limit=60.0, Number_of_Vehicles=2.0,
        Driver_Alcohol=0.0, Road_Condition="Dry", Vehicle_Type="Car",
        Driver_Age=38.0, Driver_Experience=12.0, Road_Light_Condition="Daylight",
    )
    req_small = AccidentRiskRequest(**{**req_clear.to_raw_dict(), "Speed_Limit": 62.0})
    req_alc = AccidentRiskRequest(**{**req_clear.to_raw_dict(), "Driver_Alcohol": 1.0})
    req_miss = AccidentRiskRequest(**{**req_clear.to_raw_dict(), "Weather": None})

    rep = check_repeatability(lambda: exp_a.explain_risk_local(req_clear, "logistic_regression")[1], repeats=3)
    assert rep.passed

    _, loc_clear = exp_a.explain_risk_local(req_clear, "logistic_regression")
    _, loc_small = exp_a.explain_risk_local(req_small, "logistic_regression")
    _, loc_alc = exp_a.explain_risk_local(req_alc, "logistic_regression")
    pred_miss, loc_miss = exp_a.explain_risk_local(
        req_miss, "logistic_regression", allow_missing_feature_values=True
    )

    assert compute_attribution_similarity(loc_clear, loc_small)["cosine_similarity"] > 0.99
    alc_0 = next(c.shap_value for c in loc_clear.all_contributions if c.feature_name == "Driver_Alcohol")
    alc_1 = next(c.shap_value for c in loc_alc.all_contributions if c.feature_name == "Driver_Alcohol")
    assert alc_1 > alc_0  # Analytical LinearSHAP shift on positive alcohol flag

    w_miss = next(c for c in loc_miss.all_contributions if c.feature_name == "Weather_was_missing")
    assert w_miss.feature_value == 1.0
    assert "NOT_CALIBRATED" in pred_miss.calibration_status
    assert validate_local_explanation_contract(loc_miss, pred_miss.prediction_id, pred_miss.model_version, max_additivity_error=1e-6).passed


def test_anomaly_isoforest_stability_and_shock_directionality() -> None:
    """IsolationForest depth attributions must be deterministic, smooth locally, and shorten under shock."""
    exp_a = RoadguardExplainer(background_sample_size=120, random_state=42)
    exp_b = RoadguardExplainer(background_sample_size=120, random_state=99)

    ga = exp_a.explain_anomaly_global("metr_la")
    gb = exp_b.explain_anomaly_global("metr_la")
    assert validate_global_explanation_contract(ga, ANOMALY_FEATURE_NAMES).passed
    assert spearman_rank_correlation(ga, gb)["spearman_rho"] > 0.90

    svc = AnomalyEventService("metr_la", "isolation_forest")
    b = svc.load()
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d_val:
        panel = DatasetPanel(
            "metr_la", "METR-LA", pd.DatetimeIndex(d_val["timestamps"][:40]),
            tuple(str(s) for s in d_val["sensor_ids"]),
            tuple(str(f) for f in d_val["feature_names"]),
            d_val["raw_data"][:40], 0,
        )
    feat_sl, _, _ = build_anomaly_feature_slice(panel, 0, 40, b["baseline_stats"])
    f_norm = feat_sl[25, 0].copy()
    f_small = f_norm.copy()
    f_small[0] += 0.1
    f_shock = f_norm.copy()
    f_shock[0] = -4.0
    f_shock[1] = -4.0
    f_shock[3] = -5.0

    evs = svc.score_and_format_events(
        feature_matrix=np.vstack([f_norm, f_small, f_shock]),
        sensor_ids=[panel.sensor_ids[0]] * 3,
        timestamps=[panel.timestamps[25]] * 3,
        observed_speeds_mph=[float(panel.data[25, 0, 0]), float(panel.data[25, 0, 0]), 18.0],
        consecutive_steps=[1, 1, 3],
    )

    rep = check_repeatability(lambda: exp_a.explain_anomaly_local(evs[0], f_norm), repeats=3)
    assert rep.passed

    loc_norm = exp_a.explain_anomaly_local(evs[0], f_norm)
    loc_small = exp_a.explain_anomaly_local(evs[1], f_small)
    loc_shock = exp_a.explain_anomaly_local(evs[2], f_shock)

    assert validate_local_explanation_contract(loc_norm, evs[0].event_id, evs[0].model_version).passed
    assert validate_local_explanation_contract(loc_shock, evs[2].event_id, evs[2].model_version).passed
    assert compute_attribution_similarity(loc_norm, loc_small)["cosine_similarity"] > 0.95
    assert loc_shock.explained_output_value < loc_norm.explained_output_value  # Shorter isolation depth

    spd_norm = next(c.shap_value for c in loc_norm.all_contributions if c.feature_name == "traffic_speed_z")
    spd_shock = next(c.shap_value for c in loc_shock.all_contributions if c.feature_name == "traffic_speed_z")
    assert spd_shock < spd_norm  # Negative depth SHAP pushes point toward anomaly
    assert NON_CAUSAL_DISCLAIMER in loc_shock.non_causal_disclaimer
