"""Run empirical A35 explanation validation experiments across all supported ROADGUARD models."""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import (  # noqa: E402
    RoadguardExplainer,
    check_repeatability,
    compute_attribution_similarity,
    spearman_rank_correlation,
    validate_global_explanation_contract,
    validate_local_explanation_contract,
)
from backend.app.ml.accident_risk.inference import AccidentRiskRequest  # noqa: E402
from backend.app.ml.anomaly.events import AnomalyEventService  # noqa: E402
from backend.app.ml.anomaly.features import build_anomaly_feature_slice  # noqa: E402
from backend.app.ml.traffic.forecasting_data import DatasetPanel  # noqa: E402
from backend.app.ml.traffic.inference import ForecastRequest  # noqa: E402


RESULTS_JSON = PROJECT_ROOT / "reports" / "explainability" / "explanation_validation_results.json"


def _traffic_request_from_val(ds_id: str, start_idx: int, horizon: int, speed_override_last: float = None) -> ForecastRequest:
    with np.load(PROJECT_ROOT / f"datasets/processed/traffic_forecasting/splits/{ds_id}_val.npz", allow_pickle=False) as d:
        sid = str(d["sensor_ids"][0])
        obs = [
            {"timestamp": str(d["timestamps"][i]), "traffic_speed": float(d["raw_data"][i, 0, 0])}
            for i in range(start_idx, start_idx + 15)
        ]
    if speed_override_last is not None:
        obs[-1]["traffic_speed"] = float(speed_override_last)
    return ForecastRequest(
        dataset_id=ds_id,
        sensor_id=sid,
        forecast_horizon_minutes=horizon,
        historical_observations=obs,
    )


def main() -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    exp_a = RoadguardExplainer(background_sample_size=300, random_state=42)
    exp_b = RoadguardExplainer(background_sample_size=300, random_state=99)

    report: Dict[str, Any] = {
        "schema_version": "A35.1.0",
        "traffic_validation": {},
        "risk_validation": {},
        "anomaly_validation": {},
        "graph_guard": exp_a.get_graph_explainability_status(),
    }

    # ------------------------------------------------------------------
    # 1. TRAFFIC XGBOOST VALIDATION
    # ------------------------------------------------------------------
    traffic_checks: List[Dict[str, Any]] = []
    traffic_latencies_ms: Dict[str, float] = {}
    for ds_id in ("metr_la", "pems_bay"):
        for horizon in (15, 30, 60):
            g_a = exp_a.explain_traffic_global(ds_id, horizon_minutes=horizon)
            g_b = exp_b.explain_traffic_global(ds_id, horizon_minutes=horizon)
            g_check = validate_global_explanation_contract(g_a)
            bg_stab = spearman_rank_correlation(g_a, g_b)
            traffic_checks.append({
                "dataset": ds_id,
                "horizon": horizon,
                "global_contract_passed": g_check.passed,
                "background_seed_stability": bg_stab,
            })

    # Local repeatability + small vs large perturbation on metr_la 15m
    req_base = _traffic_request_from_val("metr_la", 20, 15)
    base_speed = float(req_base.historical_observations[-1]["traffic_speed"])
    req_small = _traffic_request_from_val("metr_la", 20, 15, speed_override_last=base_speed + 0.5)
    req_drop = _traffic_request_from_val("metr_la", 20, 15, speed_override_last=max(10.0, base_speed - 25.0))
    req_zero = _traffic_request_from_val("metr_la", 20, 15, speed_override_last=0.0)
    req_60m = _traffic_request_from_val("metr_la", 20, 60)

    t0 = time.perf_counter()
    pred_base, loc_base = exp_a.explain_traffic_local(req_base)
    traffic_latencies_ms["first_call_with_init_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

    t1 = time.perf_counter()
    _, loc_small = exp_a.explain_traffic_local(req_small)
    traffic_latencies_ms["cached_local_explain_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)

    _, loc_drop = exp_a.explain_traffic_local(req_drop)
    _, loc_zero = exp_a.explain_traffic_local(req_zero)
    pred_60, loc_60 = exp_a.explain_traffic_local(req_60m)

    rep_t = check_repeatability(lambda: exp_a.explain_traffic_local(req_base)[1], repeats=3)
    c_base = validate_local_explanation_contract(loc_base, expected_prediction_id=pred_base.prediction_id, expected_model_version=pred_base.model_version)
    c_zero = validate_local_explanation_contract(loc_zero)
    zero_origin_contrib = next(c for c in loc_zero.all_contributions if c.feature_name == "origin_is_zero")
    traffic_speed_contrib_drop = next(c for c in loc_drop.all_contributions if c.feature_name == "traffic_speed")
    traffic_speed_contrib_base = next(c for c in loc_base.all_contributions if c.feature_name == "traffic_speed")

    report["traffic_validation"] = {
        "global_checks": traffic_checks,
        "local_contract_passed": c_base.passed,
        "repeatability": rep_t.to_dict(),
        "small_perturbation_plus_0_5_mph": compute_attribution_similarity(loc_base, loc_small),
        "congestion_drop_minus_25_mph": compute_attribution_similarity(loc_base, loc_drop),
        "traffic_speed_shap_base_vs_drop": [traffic_speed_contrib_base.shap_value, traffic_speed_contrib_drop.shap_value],
        "zero_speed_dropout_handling": {
            "contract_passed": c_zero.passed,
            "origin_is_zero_shap": zero_origin_contrib.shap_value,
            "origin_is_zero_val": zero_origin_contrib.feature_value,
        },
        "horizon_15_vs_60_version_check": {
            "version_15m": loc_base.model_version,
            "version_60m": loc_60.model_version,
            "versions_distinct": loc_base.model_version != loc_60.model_version,
            "similarity_15m_vs_60m": compute_attribution_similarity(loc_base, loc_60),
        },
        "latencies_ms": traffic_latencies_ms,
    }

    # ------------------------------------------------------------------
    # 2. ACCIDENT RISK VALIDATION (LogReg + RF + XGBoost)
    # ------------------------------------------------------------------
    g_lr_a = exp_a.explain_risk_global("logistic_regression")
    g_lr_b = exp_b.explain_risk_global("logistic_regression")
    g_rf = exp_a.explain_risk_global("random_forest")
    g_xgb = exp_a.explain_risk_global("xgboost")

    req_clear = AccidentRiskRequest(
        Weather="Clear", Road_Type="Highway", Time_of_Day="Morning",
        Traffic_Density=1.0, Speed_Limit=60.0, Number_of_Vehicles=2.0,
        Driver_Alcohol=0.0, Road_Condition="Dry", Vehicle_Type="Car",
        Driver_Age=38.0, Driver_Experience=12.0, Road_Light_Condition="Daylight",
    )
    req_small_risk = AccidentRiskRequest(
        Weather="Clear", Road_Type="Highway", Time_of_Day="Morning",
        Traffic_Density=1.0, Speed_Limit=62.0, Number_of_Vehicles=2.0,
        Driver_Alcohol=0.0, Road_Condition="Dry", Vehicle_Type="Car",
        Driver_Age=38.0, Driver_Experience=12.0, Road_Light_Condition="Daylight",
    )
    req_hazard = AccidentRiskRequest(
        Weather="Foggy", Road_Type="Highway", Time_of_Day="Night",
        Traffic_Density=2.0, Speed_Limit=100.0, Number_of_Vehicles=4.0,
        Driver_Alcohol=1.0, Road_Condition="Wet", Vehicle_Type="Car",
        Driver_Age=24.0, Driver_Experience=2.0, Road_Light_Condition="No Light",
    )
    req_missing = AccidentRiskRequest(
        Weather=None, Road_Type="Highway", Time_of_Day="Night",
        Traffic_Density=2.0, Speed_Limit=100.0, Number_of_Vehicles=4.0,
        Driver_Alcohol=1.0, Road_Condition="Wet", Vehicle_Type="Car",
        Driver_Age=24.0, Driver_Experience=2.0, Road_Light_Condition="No Light",
    )

    t_r0 = time.perf_counter()
    pred_rc, loc_rc = exp_a.explain_risk_local(req_clear, "logistic_regression")
    risk_first_ms = round((time.perf_counter() - t_r0) * 1000.0, 3)

    t_r1 = time.perf_counter()
    _, loc_rs = exp_a.explain_risk_local(req_small_risk, "logistic_regression")
    risk_cached_ms = round((time.perf_counter() - t_r1) * 1000.0, 3)

    pred_rh, loc_rh = exp_a.explain_risk_local(req_hazard, "logistic_regression")
    pred_rm, loc_rm = exp_a.explain_risk_local(req_missing, "logistic_regression", allow_missing_feature_values=True)

    # Also test Alcohol 0 -> 1 isolated perturbation
    req_alc = AccidentRiskRequest(**{**req_clear.to_raw_dict(), "Driver_Alcohol": 1.0})
    _, loc_alc = exp_a.explain_risk_local(req_alc, "logistic_regression")
    alc_shap_0 = next(c.shap_value for c in loc_rc.all_contributions if c.feature_name == "Driver_Alcohol")
    alc_shap_1 = next(c.shap_value for c in loc_alc.all_contributions if c.feature_name == "Driver_Alcohol")

    rep_r = check_repeatability(lambda: exp_a.explain_risk_local(req_hazard, "logistic_regression")[1], repeats=3)
    miss_flag = next(c for c in loc_rm.all_contributions if c.feature_name == "Weather_was_missing")
    miss_unk = next(c for c in loc_rm.all_contributions if c.feature_name == "Weather_Unknown")

    report["risk_validation"] = {
        "global_contracts": {
            "logistic_regression": validate_global_explanation_contract(g_lr_a).passed,
            "random_forest": validate_global_explanation_contract(g_rf).passed,
            "xgboost": validate_global_explanation_contract(g_xgb).passed,
        },
        "background_seed_stability_logreg": spearman_rank_correlation(g_lr_a, g_lr_b),
        "cross_model_global_agreement": {
            "logreg_vs_rf": spearman_rank_correlation(g_lr_a, g_rf),
            "logreg_vs_xgb": spearman_rank_correlation(g_lr_a, g_xgb),
            "rf_vs_xgb": spearman_rank_correlation(g_rf, g_xgb),
        },
        "local_contracts": {
            "clear": validate_local_explanation_contract(loc_rc, pred_rc.prediction_id, pred_rc.model_version, max_additivity_error=1e-6).passed,
            "hazard": validate_local_explanation_contract(loc_rh, pred_rh.prediction_id, pred_rh.model_version, max_additivity_error=1e-6).passed,
            "missing_weather": validate_local_explanation_contract(loc_rm, pred_rm.prediction_id, pred_rm.model_version, max_additivity_error=1e-6).passed,
        },
        "repeatability": rep_r.to_dict(),
        "small_perturbation_speed_limit_plus_2": compute_attribution_similarity(loc_rc, loc_rs),
        "regime_contrast_clear_vs_hazard": compute_attribution_similarity(loc_rc, loc_rh),
        "isolated_alcohol_0_to_1_shap": {"alcohol_0": alc_shap_0, "alcohol_1": alc_shap_1, "delta": round(alc_shap_1 - alc_shap_0, 6)},
        "missing_weather_handling": {
            "Weather_was_missing_val": miss_flag.feature_value,
            "Weather_was_missing_shap": miss_flag.shap_value,
            "Weather_Unknown_val": miss_unk.feature_value,
            "Weather_Unknown_shap": miss_unk.shap_value,
            "warnings_count": len(loc_rm.warnings),
        },
        "latencies_ms": {"first_call_with_init_ms": risk_first_ms, "cached_local_explain_ms": risk_cached_ms},
    }

    # ------------------------------------------------------------------
    # 3. ANOMALY ISOLATION FOREST VALIDATION
    # ------------------------------------------------------------------
    anom_global = {}
    for ds_id in ("metr_la", "pems_bay"):
        ga = exp_a.explain_anomaly_global(ds_id)
        gb = exp_b.explain_anomaly_global(ds_id)
        anom_global[ds_id] = {
            "contract_passed": validate_global_explanation_contract(ga).passed,
            "background_seed_stability": spearman_rank_correlation(ga, gb),
        }

    svc = AnomalyEventService("metr_la", "isolation_forest")
    b_iso = svc.load()
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d_val:
        panel_val = DatasetPanel(
            "metr_la", "METR-LA", pd.DatetimeIndex(d_val["timestamps"][:40]),
            tuple(str(s) for s in d_val["sensor_ids"]),
            tuple(str(f) for f in d_val["feature_names"]),
            d_val["raw_data"][:40], 0,
        )
    feat_sl, valid_m, _ = build_anomaly_feature_slice(panel_val, 0, 40, b_iso["baseline_stats"])
    fvec_norm = feat_sl[25, 0].copy()
    fvec_small = fvec_norm.copy()
    fvec_small[0] += 0.1
    fvec_shock = fvec_norm.copy()
    fvec_shock[0] = -4.0  # severe negative traffic_speed_z
    fvec_shock[1] = -4.0  # severe negative clean_speed_change_z
    fvec_shock[3] = -5.0  # severe conditional_hour_zscore_z

    evs = svc.score_and_format_events(
        feature_matrix=np.vstack([fvec_norm, fvec_small, fvec_shock]),
        sensor_ids=[panel_val.sensor_ids[0]] * 3,
        timestamps=[panel_val.timestamps[25]] * 3,
        observed_speeds_mph=[float(panel_val.data[25, 0, 0]), float(panel_val.data[25, 0, 0]), 18.0],
        consecutive_steps=[1, 1, 3],
    )
    t_a0 = time.perf_counter()
    loc_an = exp_a.explain_anomaly_local(evs[0], fvec_norm)
    anom_first_ms = round((time.perf_counter() - t_a0) * 1000.0, 3)

    t_a1 = time.perf_counter()
    loc_as = exp_a.explain_anomaly_local(evs[1], fvec_small)
    anom_cached_ms = round((time.perf_counter() - t_a1) * 1000.0, 3)
    loc_ash = exp_a.explain_anomaly_local(evs[2], fvec_shock)

    rep_a = check_repeatability(lambda: exp_a.explain_anomaly_local(evs[0], fvec_norm), repeats=3)
    speed_shap_norm = next(c.shap_value for c in loc_an.all_contributions if c.feature_name == "traffic_speed_z")
    speed_shap_shock = next(c.shap_value for c in loc_ash.all_contributions if c.feature_name == "traffic_speed_z")

    report["anomaly_validation"] = {
        "global_checks": anom_global,
        "local_contracts": {
            "normal": validate_local_explanation_contract(loc_an, evs[0].event_id, evs[0].model_version).passed,
            "shock": validate_local_explanation_contract(loc_ash, evs[2].event_id, evs[2].model_version).passed,
        },
        "repeatability": rep_a.to_dict(),
        "small_perturbation_0_1_z": compute_attribution_similarity(loc_an, loc_as),
        "shock_perturbation_vs_normal": compute_attribution_similarity(loc_an, loc_ash),
        "shock_depth_delta": round(loc_ash.explained_output_value - loc_an.explained_output_value, 6),
        "traffic_speed_z_depth_shap_norm_vs_shock": [speed_shap_norm, speed_shap_shock],
        "latencies_ms": {"first_call_with_init_ms": anom_first_ms, "cached_local_explain_ms": anom_cached_ms},
    }

    RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved A35 empirical validation report to: {RESULTS_JSON}")
    print(json.dumps({
        "traffic_repeatability_diff": rep_t.metrics["max_abs_shap_diff"],
        "traffic_small_cos": report["traffic_validation"]["small_perturbation_plus_0_5_mph"]["cosine_similarity"],
        "traffic_drop_cos": report["traffic_validation"]["congestion_drop_minus_25_mph"]["cosine_similarity"],
        "traffic_cached_ms": traffic_latencies_ms["cached_local_explain_ms"],
        "risk_bg_spearman": report["risk_validation"]["background_seed_stability_logreg"]["spearman_rho"],
        "risk_cross_logreg_xgb": report["risk_validation"]["cross_model_global_agreement"]["logreg_vs_xgb"]["spearman_rho"],
        "risk_small_cos": report["risk_validation"]["small_perturbation_speed_limit_plus_2"]["cosine_similarity"],
        "risk_hazard_cos": report["risk_validation"]["regime_contrast_clear_vs_hazard"]["cosine_similarity"],
        "risk_cached_ms": risk_cached_ms,
        "anom_bg_metr_spearman": anom_global["metr_la"]["background_seed_stability"]["spearman_rho"],
        "anom_small_cos": report["anomaly_validation"]["small_perturbation_0_1_z"]["cosine_similarity"],
        "anom_shock_depth_delta": report["anomaly_validation"]["shock_depth_delta"],
        "anom_speed_shap_norm_vs_shock": report["anomaly_validation"]["traffic_speed_z_depth_shap_norm_vs_shock"],
        "anom_cached_ms": anom_cached_ms,
    }, indent=2))


if __name__ == "__main__":
    main()
